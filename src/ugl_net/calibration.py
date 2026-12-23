"""Stage 05B — post-hoc SWITCH-threshold / budget calibration of the existing E1/E2 checkpoints (no training).

Pipeline (all on cached Stage 05 artefacts; held-out scenes are never read):
  1. scores: the 12 Stage 05 best checkpoints are re-applied to the cached VALIDATION features exactly as in
     Stage 05 (predict_switch_prob: bf16 autocast) -> raw head logits z and decision score sigmoid(z) (fp32).
     Two inference-time PROBES are also stored (not an ablation, nothing is retrained): the standardised
     structural input or the standardised context input replaced by its training mean (= 0 after
     standardisation).
  2. partition: deterministic spatial calibration / assessment subsets of every validation scene
     (configs/ugl_net/stage05b.yaml, fixed before any threshold result).
  3. grid: every (experiment, seed, budget, threshold) evaluated on calibration, assessment and the complete
     validation split. The gate is computed on the COMPLETE scene ranking (Stage 05 select) and only then
     restricted to a subset. Unselected voxels keep E0 exactly.
  4. selection: the pre-declared rule (calibration subset only, one common setting for the three E2 seeds).

Raw-resolution metrics are W-weighted voxel metrics (W[v, c] = labelled raw points of class c in voxel v), so
mixed-label voxels are evaluated exactly: switching voxel v moves ALL its raw points from column t1 to t2 of the
confusion matrix, whatever their individual labels (src/ugl_net/evaluation.py conventions).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.analysis.common import metrics_cm, voxel_counts
from src.ugl_net import feature_cache as fc
from src.ugl_net.common import (CFG_DIR, DATASETS_, OUT, PROJECT_ROOT, SEEDS, class_names, load_json, run_dir,
                                save_json, sha256_file)
from src.ugl_net.uncertainty_gate import select

OUT_B = OUT / "stage05b"
RESULTS_B = PROJECT_ROOT / "results/ugl_net_stage05b"
LOGS_B = PROJECT_ROOT / "research_logs/ugl_net_stage05b"
SUBSETS = ("calibration", "assessment", "full")


def load_b_cfg():
    return yaml.safe_load(open(CFG_DIR / "stage05b.yaml"))


# ----------------------------------------------------------------------------- data
class ValData:
    """Complete validation split of one dataset (cached E0 candidates, raw counts, geometry, partition)."""

    def __init__(self, ds, device="cpu"):
        from src.ugl_net.dataset import CachedSplit
        self.ds = ds
        self.names = class_names(ds)
        self.C = len(self.names)
        va = CachedSplit(ds, "validation", torch.device(device), pool="all", with_counts=True)
        self.va = va
        self.scenes = va.scenes
        self.offsets = va.offsets_full
        self.n = va.n
        self.W = va.W
        self.top1 = va.top3_np[:, 0].copy()
        self.top2 = va.top3_np[:, 1].copy()
        self.top3 = va.top3_np
        self.sub_labels = va.labels_np
        self.rank = va.rank
        fd = fc.cache_dir(ds, "validation")
        ld = lambda f: np.concatenate([np.load(fd / f"{s}_{f}.npy") for s in self.scenes])  # noqa: E731
        self.prob3 = ld("top3_prob").astype(np.float64)
        self.margin = ld("margin").astype(np.float64)
        self.entropy_norm = ld("entropy").astype(np.float64) / np.log(self.C)
        self.xyz = np.concatenate([voxel_counts(ds, "validation", s)["xyz"] for s in self.scenes])
        ar = np.arange(self.n)
        self.n_tot = self.W.sum(1).astype(np.float64)
        self.c1 = self.W[ar, self.top1].astype(np.float64)
        self.c2 = self.W[ar, self.top2].astype(np.float64)
        self.sel = {b: select(self.rank, self.offsets, b) for b in (0.02, 0.05, 0.10)}
        self.sel["all"] = np.ones(self.n, bool)
        self.part = None

    def scene_slices(self):
        return [(s, int(a), int(b)) for s, a, b in zip(self.scenes, self.offsets[:-1], self.offsets[1:])]


# ----------------------------------------------------------------------------- partition
def make_partition(xyz, offsets, stripes=6, half_buffer=1.0):
    """subset id per voxel: 0 calibration, 1 assessment, -1 buffer; plus stripe id and per-scene geometry."""
    sub = np.full(len(xyz), -1, np.int8)
    stripe = np.full(len(xyz), -1, np.int16)
    info = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        xy = xyz[a:b, :2].astype(np.float64)
        c = xy - xy.mean(0)
        w, v = np.linalg.eigh(np.cov(c.T))
        ax = v[:, -1]
        if ax[np.argmax(np.abs(ax))] < 0:
            ax = -ax
        u = c @ ax
        edges = np.quantile(u, np.linspace(0, 1, stripes + 1))
        k = np.clip(np.searchsorted(edges[1:-1], u, side="right"), 0, stripes - 1)
        dist = np.min(np.abs(u[:, None] - edges[None, 1:-1]), 1) if stripes > 1 else np.full(len(u), np.inf)
        s = np.where(k % 2 == 0, 0, 1).astype(np.int8)
        s[dist < half_buffer] = -1
        sub[a:b] = s
        stripe[a:b] = k
        info.append({"principal_axis_xy": ax.tolist(), "length_m": float(np.ptp(u)),
                     "stripe_edges_m": edges.tolist(), "stripe_widths_m": np.diff(edges).tolist()})
    return sub, stripe, info


def partition_inventory(vd: ValData, sub, info):
    rows = []
    for si, (scene, a, b) in enumerate(vd.scene_slices()):
        for sid, nm in ((0, "calibration"), (1, "assessment"), (-1, "buffer")):
            m = sub[a:b] == sid
            W = vd.W[a:b][m]
            rows.append({"dataset": vd.ds, "scene": scene, "subset": nm, "voxels": int(m.sum()),
                         "voxel_share": float(m.mean()), "raw_points_labelled": int(W.sum()),
                         **{f"raw_{n}": int(W[:, i].sum()) for i, n in enumerate(vd.names)},
                         "E0_raw_errors": float((vd.n_tot - vd.c1)[a:b][m].sum()),
                         "selected_5pct_voxels": int(vd.sel[0.05][a:b][m].sum())})
    return rows


def separation_check(xyz, sub, offsets, sample=200_000, seed=0):
    """Minimum horizontal distance between calibration and assessment voxels of the same scene (KD-tree)."""
    from scipy.spatial import cKDTree
    out = []
    rng = np.random.default_rng(seed)
    for a, b in zip(offsets[:-1], offsets[1:]):
        s = sub[a:b]
        A = xyz[a:b][s == 0, :2]
        B = xyz[a:b][s == 1, :2]
        if len(A) == 0 or len(B) == 0:
            out.append(None)
            continue
        q = B if len(B) <= sample else B[rng.choice(len(B), sample, replace=False)]
        d, _ = cKDTree(A).query(q, k=1)
        out.append(float(d.min()))
    return out


# ----------------------------------------------------------------------------- scores
@torch.no_grad()
def head_logits(model, data, mode="full", batch=1_000_000, amp=True):
    """Head logits for every voxel. mode: full | ctx_neutral | struct_neutral (inference-time probes)."""
    model.eval()
    dev = next(model.parameters()).device
    out = torch.empty(data.n, dtype=torch.float32, device=dev)
    for a in range(0, data.n, batch):
        b = min(a + batch, data.n)
        st, cx, t1, t2 = [x[a:b].to(dev, non_blocking=True) for x in (data.struct, data.ctx, data.top1, data.top2)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            if mode == "full":
                z = model(st, cx, t1, t2)
            else:
                s, c = model.normalize(st, cx)
                if mode == "ctx_neutral":
                    c = torch.zeros_like(c)
                elif mode == "struct_neutral":
                    s = torch.zeros_like(s)
                z = model.head(torch.cat([s, model.context(c)], -1), t1.long(), t2.long())
        out[a:b] = z.float()
    return out.cpu().numpy()


def checkpoint_path(exp, ds, seed):
    return run_dir(exp, ds, seed) / "checkpoints/best.pth"


def extract_scores(ds, device, log=print):
    """Re-apply the 12 best checkpoints (read-only) to the cached validation split; cached per checkpoint sha."""
    from src.models.ugl_net import build_refiner
    from src.ugl_net.dataset import CachedSplit
    from src.ugl_net.evaluation import predict_switch_prob
    d = OUT_B / "scores" / ds
    d.mkdir(parents=True, exist_ok=True)
    data = None
    out = {}
    for exp in ("E1", "E2"):
        for s in SEEDS:
            ck = checkpoint_path(exp, ds, s)
            sha = sha256_file(ck)
            f = d / f"{exp}_seed{s}.npz"
            if f.exists():
                z = np.load(f)
                if str(z["checkpoint_sha256"]) == sha:
                    out[(exp, s)] = f
                    continue
            if data is None:
                data = CachedSplit(ds, "validation", torch.device(device), pool="all")
            t = time.time()
            st = torch.load(ck, map_location=device, weights_only=False)  # project-own checkpoint (config dict)
            model = build_refiner(data.C, st["ctx_dim"], st["config"]["model"]).to(device)
            model.load_state_dict(st["model"])
            model.eval()  # nn.Module eval mode (dropout off)
            amp = st["config"]["training"].get("mixed_precision") == "bf16" and torch.device(device).type == "cuda"
            prob_ref, _ = predict_switch_prob(model, data, amp=amp)  # exact Stage 05 routine
            zf = head_logits(model, data, "full", amp=amp)
            zc = head_logits(model, data, "ctx_neutral", amp=amp)
            zs = head_logits(model, data, "struct_neutral", amp=amp)
            np.savez(f, logit=zf, logit_ctx_neutral=zc, logit_struct_neutral=zs,
                     prob_stage05_routine=prob_ref.cpu().numpy(), checkpoint_sha256=np.array(sha),
                     best_epoch=np.array(int(st["epoch"])))
            out[(exp, s)] = f
            log(f"scores {exp} {ds} seed{s}: {time.time() - t:.1f}s (best epoch {st['epoch']})")
            del model, st
    if data is not None:
        del data
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def load_scores(ds):
    d = OUT_B / "scores" / ds
    res = {}
    for exp in ("E1", "E2"):
        for s in SEEDS:
            z = np.load(d / f"{exp}_seed{s}.npz")
            res[(exp, s)] = {k: z[k] for k in z.files}
            # decision score = exactly the Stage 05 routine output (torch.sigmoid of the fp32 logit, float32)
            res[(exp, s)]["score"] = res[(exp, s)]["prob_stage05_routine"].astype(np.float32)
    return res


# ----------------------------------------------------------------------------- evaluation
class Evaluator:
    """Exact raw-point (W-weighted) and voxel-level metrics of 'switch set S' predictions on a subset mask."""

    def __init__(self, vd: ValData, masks: dict):
        self.vd = vd
        self.masks = masks
        C = vd.C
        self.base = {}
        lab = vd.sub_labels.astype(np.int64)
        self.ok = lab != 255
        self.lab = lab
        for k, m in masks.items():
            cm = np.zeros((C, C), np.float64)
            for c in range(C):
                cm[c] = np.bincount(vd.top1[m], weights=vd.W[m, c], minlength=C)
            okm = m & self.ok
            cmv = np.bincount(lab[okm] * C + vd.top1[okm], minlength=C * C).reshape(C, C).astype(np.float64)
            self.base[k] = (cm, cmv)

    def confusion(self, S, subset):
        vd, C = self.vd, self.vd.C
        m = self.masks[subset]
        Sm = S & m
        cm, cmv = (x.copy() for x in self.base[subset])
        if Sm.any():
            Ws = vd.W[Sm]
            t1, t2 = vd.top1[Sm], vd.top2[Sm]
            for c in range(C):
                cm[c] -= np.bincount(t1, weights=Ws[:, c], minlength=C)
                cm[c] += np.bincount(t2, weights=Ws[:, c], minlength=C)
            okS = Sm & self.ok
            l = self.lab[okS]
            cmv -= np.bincount(l * C + vd.top1[okS], minlength=C * C).reshape(C, C)
            cmv += np.bincount(l * C + vd.top2[okS], minlength=C * C).reshape(C, C)
        return cm, cmv, Sm

    def evaluate(self, S, subset, sel=None):
        vd = self.vd
        m = self.masks[subset]
        cm, cmv, Sm = self.confusion(S, subset)
        mt, mv = metrics_cm(cm), metrics_cm(cmv)
        E = float((vd.n_tot - vd.c1)[m].sum())
        K = float(vd.c1[m].sum())
        T = float(vd.n_tot[m].sum())
        Cc = float(vd.c2[Sm].sum())
        H = float(vd.c1[Sm].sum())
        sw_raw = float(vd.n_tot[Sm].sum())
        r = {"mIoU": mt["mIoU"], "OA": mt["OA"], "mAcc": mt["mAcc"], "macro_F1": mt["macro_F1"],
             "voxel_mIoU": mv["mIoU"], "voxel_OA": mv["OA"], "voxel_mAcc": mv["mAcc"], "voxel_macro_F1": mv["macro_F1"],
             "subset_voxels": int(m.sum()), "subset_raw_points": T, "E0_errors": E, "E0_correct": K,
             "switched_voxels": int(Sm.sum()), "switched_raw_points": sw_raw,
             "switch_rate_voxels": float(Sm.sum() / max(m.sum(), 1)), "switch_rate_raw": sw_raw / T if T else None,
             "corrected": Cc, "corrupted": H, "wrong_to_wrong_switched": float((vd.n_tot - vd.c1 - vd.c2)[Sm].sum()),
             "C2C": K - H, "C2I": H, "I2C": Cc, "I2I": E - Cc,
             "net_corrected": Cc - H, "ECR": Cc / E if E else None, "HCR": H / K if K else None,
             "switch_precision": Cc / sw_raw if sw_raw else None,
             "outside_top2_fraction_of_errors": float((vd.n_tot - vd.c1 - vd.c2)[m].sum() / E) if E else None}
        if sel is not None:
            sm = sel & m
            r.update(selected_voxels=int(sm.sum()), selected_voxel_pct=100.0 * sm.sum() / max(m.sum(), 1),
                     selected_raw_points=float(vd.n_tot[sm].sum()),
                     selected_raw_pct=100.0 * float(vd.n_tot[sm].sum()) / T if T else None)
        for i, n in enumerate(vd.names):
            r[f"IoU_{n}"] = float(mt["IoU"][i])
            r[f"prec_{n}"] = float(mt["precision"][i])
            r[f"rec_{n}"] = float(mt["recall"][i])
        return r, cm


def masks_from_partition(sub):
    return {"calibration": sub == 0, "assessment": sub == 1, "full": np.ones(len(sub), bool)}


def run_grid(vd: ValData, scores, cfg, log=print):
    ev = Evaluator(vd, vd.masks)
    rows = []
    thr = [float(t) for t in cfg["decision"]["thresholds"]]
    e0 = {}
    for sub in SUBSETS:
        r, _ = ev.evaluate(np.zeros(vd.n, bool), sub, vd.sel["all"])
        e0[sub] = r
        rows.append({"dataset": vd.ds, "experiment": "E0", "seed": -1, "budget": "none", "threshold": "KEEP_ALL",
                     "rule": "keep", "subset": sub, **r})
    for exp in ("E1", "E2"):
        budgets = cfg["decision"][f"budgets_{exp}"]
        for s in SEEDS:
            sc = scores[(exp, s)]["score"]
            t0 = time.time()
            for b in budgets:
                bk = "all" if b == "all" else float(b)
                sel = vd.sel[bk]
                for t in thr:
                    S = (sc >= t) & sel
                    for sub in SUBSETS:
                        r, _ = ev.evaluate(S, sub, sel)
                        rows.append({"dataset": vd.ds, "experiment": exp, "seed": s, "budget": str(b),
                                     "threshold": f"{t:.2f}", "rule": ">=", "subset": sub, **r})
                # Stage 05 reproduction (strict ">" at 0.5)
                S = (sc > 0.5) & sel
                for sub in SUBSETS:
                    r, _ = ev.evaluate(S, sub, sel)
                    rows.append({"dataset": vd.ds, "experiment": exp, "seed": s, "budget": str(b),
                                 "threshold": "0.50", "rule": ">", "subset": sub, **r})
            log(f"grid {vd.ds} {exp} seed{s}: {time.time() - t0:.1f}s")
    df = pd.DataFrame(rows)
    for sub in SUBSETS:
        m = df.subset == sub
        df.loc[m, "E0_mIoU"] = e0[sub]["mIoU"]
        df.loc[m, "E0_OA"] = e0[sub]["OA"]
    df["dmIoU_pp"] = 100 * (df.mIoU - df.E0_mIoU)
    df["dOA_pp"] = 100 * (df.OA - df.E0_OA)
    return df


AGG_COLS = ["mIoU", "OA", "mAcc", "macro_F1", "voxel_mIoU", "voxel_OA", "dmIoU_pp", "dOA_pp", "corrected",
            "corrupted", "net_corrected", "ECR", "HCR", "switch_precision", "switched_voxels", "switched_raw_points",
            "switch_rate_voxels", "switch_rate_raw", "selected_voxels", "selected_voxel_pct", "selected_raw_points",
            "selected_raw_pct", "C2C", "C2I", "I2C", "I2I"]


def aggregate(df, keys=("dataset", "experiment", "budget", "threshold", "rule", "subset")):
    cols = [c for c in AGG_COLS if c in df.columns] + [c for c in df.columns if c.startswith("IoU_")]
    g = df.groupby(list(keys), sort=False)[cols]
    out = g.mean().add_suffix("_mean")
    sd = g.std(ddof=1).add_suffix("_sd")
    mn = g.min().add_suffix("_min")
    mx = g.max().add_suffix("_max")
    n = g.size().rename("n_seeds")
    res = pd.concat([out, sd, mn, mx, n], axis=1).reset_index()
    e0 = df[["dataset", "subset", "E0_mIoU", "E0_OA"]].drop_duplicates()
    return res.merge(e0, on=["dataset", "subset"], how="left")


# ----------------------------------------------------------------------------- selection
def select_protocol(agg, ds, cfg):
    """Pre-declared rule on the CALIBRATION subset; returns a dict describing the decision."""
    sc = cfg["selection"]
    a = agg[(agg.dataset == ds) & (agg.experiment == "E2") & (agg.subset == "calibration") & (agg.rule == ">=")].copy()
    e0m, e0o = float(a.E0_mIoU.iloc[0]), float(a.E0_OA.iloc[0])
    orig = a[(a.budget == "0.05") & (a.threshold == "0.50")].iloc[0]
    a["budget_f"] = a.budget.astype(float)
    a["thr_f"] = a.threshold.astype(float)
    tol = sc["tie_tolerance_pp"] / 100.0

    def pick(feas):
        best = feas.mIoU_mean.max()
        tied = feas[feas.mIoU_mean >= best - tol].copy()
        tied = tied.sort_values(["OA_mean", "corrupted_mean", "budget_f", "thr_f"],
                                ascending=[False, True, True, False], kind="mergesort")
        return tied.iloc[0], tied

    prim = a[(a.mIoU_mean > e0m) & (a.OA_mean >= e0o)]
    res = {"dataset": ds, "E0_calibration": {"mIoU": e0m, "OA": e0o},
           "original_E2_calibration": {"budget": 0.05, "threshold": 0.5, "mIoU": float(orig.mIoU_mean),
                                       "OA": float(orig.OA_mean), "HCR": float(orig.HCR_mean),
                                       "corrupted": float(orig.corrupted_mean)},
           "n_candidates": int(len(a)), "n_primary_feasible": int(len(prim))}
    if len(prim):
        row, tied = pick(prim)
        res.update(status="PRIMARY", label="strict improvement on calibration (mIoU > E0 and OA >= E0)")
    else:
        sec = a[(a.mIoU_mean > e0m) & (a.OA_mean >= e0o - sc["secondary_max_OA_drop_pp"] / 100.0)
                & (a.HCR_mean <= sc["secondary_hcr_ratio_max"] * float(orig.HCR_mean))]
        res["n_secondary_feasible"] = int(len(sec))
        if len(sec):
            row, tied = pick(sec)
            res.update(status="SECONDARY_TRADEOFF",
                       label="TRADE-OFF: positive mIoU gain with OA loss <= 0.10 pp and >= 20 % lower HCR")
        else:
            res.update(status="RETAIN_ORIGINAL", label="calibration did not produce a satisfactory replacement",
                       budget=0.05, threshold=0.5)
            return res
    res.update(budget=float(row.budget_f), threshold=float(row.thr_f),
               calibration={"mIoU": float(row.mIoU_mean), "mIoU_sd": float(row.mIoU_sd), "OA": float(row.OA_mean),
                            "OA_sd": float(row.OA_sd), "dmIoU_pp": float(row.dmIoU_pp_mean),
                            "dOA_pp": float(row.dOA_pp_mean), "HCR": float(row.HCR_mean),
                            "corrupted": float(row.corrupted_mean), "corrected": float(row.corrected_mean)},
               tied_candidates=[(float(r.budget_f), float(r.thr_f), float(r.mIoU_mean), float(r.OA_mean))
                                for r in tied.itertuples()],
               same_as_original=bool(abs(row.budget_f - 0.05) < 1e-9 and abs(row.thr_f - 0.5) < 1e-9))
    return res


def pareto_mask(df, maximize=("mIoU_mean", "OA_mean"), minimize=("HCR_mean", "budget_f")):
    X = np.column_stack([df[c].to_numpy(float) for c in maximize] + [-df[c].to_numpy(float) for c in minimize])
    nd = np.ones(len(X), bool)
    for i in range(len(X)):
        dom = np.all(X >= X[i], 1) & np.any(X > X[i], 1)
        nd[i] = not dom.any()
    return nd


def budget_count_check(vd: ValData):
    """Selected counts must equal ceil(b * n_scene) per scene (Stage 05 convention)."""
    ok = True
    for b in (0.02, 0.05, 0.10):
        for _, a, e in vd.scene_slices():
            ok &= int(vd.sel[b][a:e].sum()) == min(e - a, int(math.ceil(round(b * (e - a), 9))))
    return ok


def reproduce_stage05(vd: ValData, scores, grid):
    """Compare re-applied scores and threshold-0.5 metrics with the stored Stage 05 artefacts."""
    rows = []
    setting = {("E1", "all"): "E1", ("E1", "0.02"): "E1_gate_0.02", ("E1", "0.05"): "E1_gate_0.05",
               ("E1", "0.1"): "E1_gate_0.10", ("E2", "0.02"): "E2_budget_0.02", ("E2", "0.05"): "E2_budget_0.05",
               ("E2", "0.1"): "E2_budget_0.10"}
    for exp in ("E1", "E2"):
        for s in SEEDS:
            rd = run_dir(exp, vd.ds, s)
            met = load_json(rd / "metrics.json")
            refm = load_json(rd / "evaluation/refinement_metrics.json")["settings"]
            stored = np.concatenate([np.load(rd / "predictions/validation" / f"{sc}_switch_prob.npy")
                                     for sc in vd.scenes]).astype(np.float32)
            z = scores[(exp, s)]
            p = (1.0 / (1.0 + np.exp(-z["logit"].astype(np.float64)))).astype(np.float32)
            pr = z["prob_stage05_routine"]
            for (e, b), name in setting.items():
                if e != exp:
                    continue
                g = grid[(grid.experiment == exp) & (grid.seed == s) & (grid.budget == b) & (grid.subset == "full")
                         & (grid.threshold == "0.50")]
                for rule in (">", ">="):
                    r = g[g.rule == rule].iloc[0]
                    rows.append({"dataset": vd.ds, "experiment": exp, "seed": s, "setting": name, "rule": rule,
                                 "stored_mIoU": met["settings"][name]["mIoU"], "reproduced_mIoU": r.mIoU,
                                 "abs_diff_mIoU": abs(met["settings"][name]["mIoU"] - r.mIoU),
                                 "stored_OA": met["settings"][name]["OA"], "reproduced_OA": r.OA,
                                 "abs_diff_OA": abs(met["settings"][name]["OA"] - r.OA),
                                 "stored_corrected": refm[name]["corrected"], "reproduced_corrected": r.corrected,
                                 "stored_corrupted": refm[name]["corrupted"], "reproduced_corrupted": r.corrupted,
                                 "stored_switched_voxels": refm[name]["switched_voxels"],
                                 "reproduced_switched_voxels": int(r.switched_voxels),
                                 "max_abs_score_diff_vs_stage05_routine": float(np.abs(p - pr).max()),
                                 "max_abs_score_diff_vs_stored_fp16": float(np.abs(p - stored).max()),
                                 "voxels_score_exactly_0.5": int((z["score"] == 0.5).sum()),
                                 "best_epoch": int(z["best_epoch"])})
    return pd.DataFrame(rows)
