"""Stage 07B post-hoc analysis (VALIDATION split only; no held-out data, no API).

Historical methods (E0, E2, E3-CPAR, E4-Rule, E4-LG) are taken from the Stage 07 Revised full-resolution validation
analysis (identical protocol; their per-run block confusion matrices are reused for paired bootstraps). For every new
Dynamic run the validation P(SWITCH) is recomputed for
  * Table A — best_upto_e050.pth (best checkpoint within epochs 1-50; primary matched comparison),
  * Table B — best.pth (best checkpoint across the complete adaptive run; identical file -> same result reused),
and checked against the run's metrics.json (best.pth). Then: operating points, per-class metrics, corrections, pair
corrections, Toronto Road / Road_marking diagnostics, paired 20 m spatial-block bootstraps, dynamic-modulation
behaviour (per-voxel weights and gates on the primary-gate voxels), inference-only prior / gate interventions on
E6-Dynamic-LG, and computational efficiency.

Outputs: outputs/ugl_net/stage07b/analysis/ (private arrays) + ANALYSIS.json (aggregates only).
"""
from __future__ import annotations

import csv
import time

import numpy as np
import torch
import yaml

from src.ugl_net import feature_cache as fc
from src.ugl_net.common import CFG_DIR, DATASETS_, OUT, SEEDS, class_names, load_json, run_dir, save_json, sha256_file
from src.ugl_net.cpar.analysis import Val, block_bootstrap, evaluate, secondary_points
from src.ugl_net.cpar.analysis import load_model as load_static
from src.ugl_net.cpar.dynamic_model import build_dynamic
from src.ugl_net.cpar.dynamic_trainer import EXPERIMENTS
from src.ugl_net.cpar.feature_groups import G, GROUP_IDS
from src.ugl_net.cpar.prior_bank import load_bank, shuffled, to_tensor
from src.ugl_net.cpar.trainer import bank_path
from src.ugl_net.dataset import CachedSplit
from src.ugl_net.evaluation import predict_switch_prob
from src.utils.common import now

A = OUT / "stage07b" / "analysis"
A7 = OUT / "stage07_revised" / "analysis"
HIST = ["E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"]
CK_A, CK_B = "best_upto_e050.pth", "best.pth"
COMPARISONS = {
    "A_Dyn_minus_E2": ("E5_Dynamic", "E2"),
    "B1_Dyn_minus_E3CPAR": ("E5_Dynamic", "E3_CPAR"),
    "B2_DynRule_minus_E4Rule": ("E6_Dynamic_Rule", "E4_Rule"),
    "B3_DynLG_minus_E4LG": ("E6_Dynamic_LG", "E4_LG_CPAR"),
    "C_DynRule_minus_Dyn": ("E6_Dynamic_Rule", "E5_Dynamic"),
    "D_DynLG_minus_Dyn": ("E6_Dynamic_LG", "E5_Dynamic"),
    "E_DynLG_minus_DynRule": ("E6_Dynamic_LG", "E6_Dynamic_Rule"),
    "X_DynRule_minus_E2": ("E6_Dynamic_Rule", "E2"),
    "X_DynLG_minus_E2": ("E6_Dynamic_LG", "E2"),
}
COVARIATE_GROUPS = ["column_height", "local_vertical_offset", "linearity", "planarity", "scattering", "density",
                    "local_extent", "candidate_support", "semantic_context"]


def cfg():
    return yaml.safe_load(open(CFG_DIR / "stage07b.yaml"))


def run_complete(exp, ds, s):
    rd = run_dir(exp, ds, s)
    return ((load_json(rd / "status.json", {}) or {}).get("status") == "COMPLETED" and (rd / "metrics.json").exists()
            and (rd / "checkpoints" / CK_B).exists() and (rd / "checkpoints" / CK_A).exists())


def available_dynamic(ds):
    return [e for e in EXPERIMENTS if all(run_complete(e, ds, s) for s in SEEDS)]


def load_dyn(exp, ds, seed, dev, ckname):
    ck = torch.load(run_dir(exp, ds, seed) / "checkpoints" / ckname, map_location="cpu", weights_only=False)  # own
    st = ck["model"]
    m = build_dynamic(len(class_names(ds)), ck["ctx_dim"], ck["config"]["model"], st["column_group"].tolist(), G,
                      st["pair_prior"], seed)
    m.load_state_dict(st, strict=True)
    return m.to(dev).eval(), ck


def _spearman(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def _corr(a, b):
    a, b = np.ravel(a), np.ravel(b)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def e2_predictions(ds, seed, va):
    """Saved per-voxel final predictions of historical E2 (same seed), primary setting, validation split."""
    pd_ = run_dir("E2", ds, seed) / "predictions/validation"
    p = np.concatenate([np.load(pd_ / f"{s}_pred_primary.npy") for s in va.scenes]).astype(np.int64)
    return p if len(p) == va.n else None


def modulation_terms(m, V, idx, chunk=200_000):
    """fp32 per-voxel modulation terms for the voxels idx (validation), plus normalised covariates."""
    va, dev = V.va, V.dev
    out = {k: [] for k in ("gate", "log_w", "learned", "semantic")}
    cov = {g: [] for g in COVARIATE_GROUPS}
    cg = m.column_group.cpu().numpy()
    ii = torch.as_tensor(idx, device=va.struct.device)
    with torch.no_grad():
        for a in range(0, len(idx), chunk):
            j = ii[a:a + chunk]
            s, c = m.normalize(va.struct[j].to(dev), va.ctx[j].to(dev))
            t = m.terms(c, va.top1[j].to(dev), va.top2[j].to(dev))
            for k in out:
                out[k].append(t[k].float().cpu().numpy())
            cn = c.float().cpu().numpy()
            for g in COVARIATE_GROUPS:
                cov[g].append(cn[:, cg == GROUP_IDS.index(g)].mean(1))
    return {k: np.concatenate(v) for k, v in out.items()}, {g: np.concatenate(v) for g, v in cov.items()}


def dynamic_behaviour(m, V, idx, e2_pred, dc, tag):
    T, cov = modulation_terms(m, V, idx)
    C = V.C
    t1, t2 = V.t1[idx], V.t2[idx]
    key = t1 * C + t2
    lw, gate = T["log_w"], T["gate"]
    gbar = gate.mean(1)
    rng = np.random.default_rng(dc["seed"])
    pairs = {}
    within_num = np.zeros(G)
    for k in np.unique(key):
        sel = np.flatnonzero(key == k)
        if len(sel) < dc["min_pair_voxels"]:
            continue
        if len(sel) > dc["max_voxels_per_pair"]:
            sel = rng.choice(sel, dc["max_voxels_per_pair"], replace=False)
        x = lw[sel]
        pairs[f"{V.names[k // C]}->{V.names[k % C]}"] = {
            "n": int((key == k).sum()), "mean_log_w": x.mean(0).tolist(), "sd_log_w": x.std(0).tolist(),
            "mean_weight": np.exp(x).mean(0).tolist(), "gate_mean": gate[sel].mean(0).tolist(),
            "gate_sd": gate[sel].std(0).tolist(), "within_pair_sd_mean": float(x.std(0).mean()),
            "gate_sd_mean": float(gate[sel].std(0).mean()),
            "effective_prior_mean_abs": float(np.abs(0.30 * T["semantic"][sel]).mean()),
            "learned_mean_abs": float(np.abs(0.35 * T["learned"][sel]).mean())}
    # variance decomposition of log-weights into within-pair and between-pair parts (all selected voxels)
    tot = lw.var(0)
    for k in np.unique(key):
        sel = key == k
        within_num += sel.sum() * lw[sel].var(0)
    within = within_num / len(lw)
    lab = V.va.labels_np[idx].astype(np.int64)
    valid = lab != 255
    cats = {"gt_is_top1(keep_correct)": valid & (lab == t1), "gt_is_top2(switch_correct)": valid & (lab == t2),
            "gt_neither": valid & (lab != t1) & (lab != t2)}
    by_cat = {k: {"n": int(v.sum()), "gate_mean": float(gbar[v].mean()) if v.any() else None} for k, v in cats.items()}
    by_e2 = None
    if e2_pred is not None:
        e2w = valid & (e2_pred[idx] != lab)
        e2c = valid & (e2_pred[idx] == lab)
        by_e2 = {"E2_correct": {"n": int(e2c.sum()), "gate_mean": float(gbar[e2c].mean()) if e2c.any() else None},
                 "E2_wrong": {"n": int(e2w.sum()), "gate_mean": float(gbar[e2w].mean()) if e2w.any() else None}}
    sub = rng.choice(len(idx), min(len(idx), 200_000), replace=False)
    corr = {"uncertainty_margin": _spearman(gbar[sub], V.va.margin_np[idx][sub])}
    for g in COVARIATE_GROUPS:
        corr[f"{g}(mean z)"] = _spearman(gbar[sub], cov[g][sub])
    hist = np.histogram(gate.ravel(), bins=50, range=(0, 1))[0]
    sat = float(((gate < 0.05) | (gate > 0.95)).mean())
    res = {"n_selected_voxels": int(len(idx)), "n_pairs_analysed": len(pairs),
           "gate_mean": float(gate.mean()), "gate_sd": float(gate.std()), "gate_saturation_fraction": sat,
           "gate_mean_per_group": dict(zip(GROUP_IDS, gate.mean(0).tolist())),
           "gate_sd_per_group": dict(zip(GROUP_IDS, gate.std(0).tolist())),
           "gate_sd_within_pair_mean": float(np.mean([p["gate_sd_mean"] for p in pairs.values()])) if pairs else None,
           "log_w_total_var": float(tot.mean()), "log_w_within_pair_var": float(within.mean()),
           "within_pair_variance_fraction": float(within.sum() / tot.sum()) if tot.sum() > 0 else None,
           "within_pair_sd_mean": float(np.mean([p["within_pair_sd_mean"] for p in pairs.values()])) if pairs else None,
           "between_pair_sd_of_means": float(np.std([p["mean_log_w"] for p in pairs.values()], 0).mean()) if pairs else None,
           "learned_mean_abs": float(np.abs(0.35 * T["learned"]).mean()),
           "effective_prior_mean_abs": float(np.abs(0.30 * T["semantic"]).mean()),
           "corr_learned_vs_semantic": _corr(T["learned"], T["semantic"]),
           "mean_log_w_per_group": dict(zip(GROUP_IDS, lw.mean(0).tolist())),
           "min_weight": float(np.exp(lw.min())), "max_weight": float(np.exp(lw.max())),
           "gate_by_gt_category(diagnostic)": by_cat, "gate_by_E2_correctness(diagnostic)": by_e2,
           "spearman_gate_mean_vs": corr, "pairs": pairs}
    np.savez_compressed(A / f"dynamic_{tag}.npz", gate_hist=hist,
                        sample_key=key[sub[:50_000]], sample_log_w=lw[sub[:50_000]].astype(np.float16),
                        sample_gate=gate[sub[:50_000]].astype(np.float16))
    return res


def _rms_offdiag(P):
    C = P.shape[0]
    m = ~np.eye(C, dtype=bool)
    return float(np.sqrt((P[m] ** 2).mean()))


def interventions(m, V, prim, banks, gconsts, idx):
    """Inference-only replacement of the prior buffer / the gates in a trained E6-Dynamic-LG model (no retraining)."""
    out = {}
    orig = m.pair_prior.clone()
    samp = idx[:: max(1, len(idx) // 50_000)]
    base, _ = modulation_terms(m, V, samp)

    def one(name):
        p2, _ = predict_switch_prob(m, V.va, amp=True)
        ev, _ = evaluate(V, p2.cpu().numpy(), prim["budget"], prim["threshold"])
        T, _ = modulation_terms(m, V, samp)
        out[name] = {k: ev[k] for k in ("mIoU", "OA", "corrected", "corrupted", "net_corrected_points",
                                        "switch_rate_voxels")}
        out[name]["mean_abs_change_log_w"] = float(np.abs(T["log_w"] - base["log_w"]).mean())
        out[name]["mean_gate"] = float(T["gate"].mean())
        if "mIoU_7class_excl_Road_marking" in ev:
            out[name]["mIoU_7class"] = ev["mIoU_7class_excl_Road_marking"]
    for bk, P in banks.items():
        m.pair_prior.copy_(torch.as_tensor(P, device=m.pair_prior.device))
        one(bk)
    m.pair_prior.copy_(orig)
    for gcv in gconsts:
        m.gate_override = float(gcv)
        one(f"llm_gate_fixed_{gcv:g}")
    m.gate_override = None
    return out


def training_info(exp, ds, s):
    rd = run_dir(exp, ds, s)
    mj, st = load_json(rd / "metrics.json"), load_json(rd / "status.json", {})
    hist = list(csv.DictReader(open(rd / "training_history.csv")))
    cka = torch.load(rd / "checkpoints" / CK_A, map_location="cpu", weights_only=False)  # own checkpoint
    lst = torch.load(rd / "checkpoints/last.pth", map_location="cpu", weights_only=False)  # own checkpoint
    ctl = lst["controller"]["state"]
    man = load_json(rd / "dynamic_manifest.json", {})
    return {"epochs_trained": mj["epochs_trained"], "optimizer_updates": mj["optimizer_updates"],
            "best_epoch_overall": mj["best_epoch"], "best_epoch_within_50": int(cka["epoch"]),
            "stop_reason": mj["stop_reason"], "extended_beyond_100": bool(ctl.get("extended")),
            "extension_record": ctl.get("extension_record"), "early_stopping_counter_final": ctl["since_improve"],
            "patience_reference_score": ctl["patience_ref"], "raw_best_score": ctl["best"],
            "final_lr": float(hist[-1]["lr"]), "train_seconds": st.get("train_seconds"),
            "train_seconds_per_epoch": (st.get("train_seconds") or 0) / max(1, mj["epochs_trained"]),
            "peak_vram_GB": st.get("gpu_peak_mem_GB"),
            "val_mIoU_history": [float(h["val_mIoU"]) for h in hist],
            "best_A_sha256": sha256_file(rd / "checkpoints" / CK_A), "best_B_sha256": sha256_file(rd / "checkpoints" / CK_B),
            "init_common_sha256": man.get("initial_common_state_sha256"),
            "init_modulator_sha256": man.get("initial_modulator_state_sha256"),
            "prior_bank_sha256": man.get("bank_content_sha256"),
            "common_init_equals_E2": man.get("common_init_equals_historical_E2_initial"),
            "metrics_json_primary_mIoU": mj["primary"]["mIoU"]}


def common_budget(D):
    """Matched Dynamic triplets: best validation mIoU (training history) at the largest common completed budget."""
    out = {}
    for s in SEEDS:
        hs = {e: D["runs"][f"{e}_seed{s}"]["training"]["val_mIoU_history"] for e in EXPERIMENTS
              if f"{e}_seed{s}" in D["runs"]}
        if len(hs) < len(EXPERIMENTS):
            continue
        n = min(len(h) for h in hs.values())
        out[f"seed{s}"] = {"common_epochs": n, "common_updates": n * 500,
                           "best_val_mIoU_within_common": {e: max(h[:n]) for e, h in hs.items()},
                           "best_val_mIoU_within_50": {e: max(h[:50]) for e, h in hs.items()}}
    return out


def run_all(dev="cuda", log=print):
    c = cfg()
    A.mkdir(parents=True, exist_ok=True)
    sec = secondary_points()
    prim = c["evaluation"]["primary"]
    hist_an = load_json(A7 / "ANALYSIS.json")
    out = {"created": now(), "primary": prim, "secondary": sec, "datasets": {}, "historical_source":
           str(A7 / "ANALYSIS.json")}
    for ds in DATASETS_:
        t0 = time.time()
        V = Val(ds, dev, c["comparison"]["block_bootstrap"]["block_m"])
        log(f"[analysis07b] {ds}: {V.va.n} validation voxels, {V.n_blocks} blocks ({time.time() - t0:.0f}s)")
        H = hist_an["datasets"][ds]
        D = {"n_voxels": int(V.va.n), "n_blocks": int(V.n_blocks), "classes": V.names, "E0": H["E0"],
             "historical_runs": {k: {kk: vv for kk, vv in v.items() if kk not in ("masking",)}
                                 for k, v in H["runs"].items()},
             "runs": {}, "methods": available_dynamic(ds)}
        hb = np.load(A7 / f"block_cm_{ds}.npz")
        blocks_A = {k: hb[k] for k in hb.files}
        blocks_B = dict(blocks_A)
        sel_idx = np.flatnonzero(V.selection(prim["budget"]))
        banks = {k: to_tensor(load_bank(bank_path(k, ds))) for k in ("neutral", "rule", "llm")}
        banks["shuffled_llm"] = to_tensor(shuffled(load_bank(bank_path("llm", ds)), c["interventions"]["shuffle_seed"]))
        scale = _rms_offdiag(banks["rule"]) / _rms_offdiag(banks["llm"])
        banks["llm_magnitude_matched_to_rule"] = banks["llm"] * scale
        D["prior_magnitude"] = {"rms_rule": _rms_offdiag(banks["rule"]), "rms_llm": _rms_offdiag(banks["llm"]),
                                "llm_scale_for_magnitude_match": scale}
        D["dynamic"] = {}
        for exp in D["methods"]:
            for s in SEEDS:
                key = f"{exp}_seed{s}"
                r = {"method": exp, "seed": s, "training": training_info(exp, ds, s)}
                for tag, ck in (("A", CK_A), ("B", CK_B)):
                    if tag == "B" and r["training"]["best_A_sha256"] == r["training"]["best_B_sha256"]:
                        r["B"] = {"same_checkpoint_as_A": True}
                        blocks_B[key] = blocks_A[key]
                        continue
                    m, ckd = load_dyn(exp, ds, s, dev, ck)
                    prob = predict_switch_prob(m, V.va, amp=True)[0].cpu().numpy()
                    ev, fin = evaluate(V, prob, prim["budget"], prim["threshold"])
                    ev2, _ = evaluate(V, prob, sec[ds]["budget"], sec[ds]["threshold"])
                    ev2.pop("confusion_matrix", None)
                    r[tag] = {"checkpoint": ck, "epoch": int(ckd["epoch"]), "primary": ev, "secondary": ev2}
                    (blocks_A if tag == "A" else blocks_B)[key] = V.block_cm(fin)
                    if tag == "A":
                        e2p = e2_predictions(ds, s, V.va)
                        r["dynamic_behaviour"] = dynamic_behaviour(m, V, sel_idx, e2p, c["dynamic_analysis"],
                                                                   f"{ds}_{key}")
                        if exp == "E6_Dynamic_LG":
                            r["interventions"] = interventions(m, V, prim, banks, c["interventions"]["gate_constants"],
                                                               sel_idx)
                    del m
                    torch.cuda.empty_cache()
                bprim = r["B"]["primary"] if "primary" in r["B"] else r["A"]["primary"]
                r["recompute_abs_diff_mIoU"] = abs(r["training"]["metrics_json_primary_mIoU"] - bprim["mIoU"])
                D["runs"][key] = r
                log(f"[analysis07b] {ds} {key}: A mIoU {r['A']['primary']['mIoU']:.4f} (ep {r['A']['epoch']}) | "
                    f"B {bprim['mIoU']:.4f} | recompute diff {r['recompute_abs_diff_mIoU']:.2e}")
        np.savez_compressed(A / f"block_cm_A_{ds}.npz", **blocks_A)
        bc = dict(c["comparison"]["block_bootstrap"])
        D["bootstrap_A"] = _bootstrap(blocks_A, bc)
        D["bootstrap_B"] = _bootstrap(blocks_B, bc)
        D["common_budget"] = common_budget(D)
        out["datasets"][ds] = D
        del V
        torch.cuda.empty_cache()
    save_json(A / "ANALYSIS.json", out)
    return out


def _bootstrap(blocks, bc):
    from src.ugl_net.cpar import analysis as an7
    orig = an7.COMPARISONS
    an7.COMPARISONS = COMPARISONS
    try:
        return block_bootstrap(blocks, bc)
    finally:
        an7.COMPARISONS = orig


def efficiency(dev="cuda", log=print):
    """Parameters, analytic MACs per voxel, cached refinement-head latency (CUDA warm-up + synchronisation) and
    end-to-end estimate; identical conditions for E2, static E3-CPAR and the three Dynamic variants (seed 42)."""
    ec = cfg()["efficiency"]
    res = {}
    for ds in DATASETS_:
        va = CachedSplit(ds, "validation", dev, pool="all")
        fman = load_json(fc.cache_dir(ds, "validation") / "manifest.json")
        from src.ugl_net import context_features as cfm
        cman = load_json(cfm.cache_dir(ds, "validation") / "manifest.json")
        res[ds] = {"voxels": int(va.n)}
        D = va.ctx_dim
        for exp in ["E2", "E3_CPAR"] + available_dynamic(ds):
            if exp in ("E2", "E3_CPAR"):
                m, _ = load_static(exp, ds, 42, dev)
            else:
                m, _ = load_dyn(exp, ds, 42, dev, CK_A)
            for _ in range(ec["warmup_iters"]):
                predict_switch_prob(m, va, amp=True)
            ts = [predict_switch_prob(m, va, amp=True)[1] for _ in range(ec["timed_iters"])]
            macs = D * 128 + 128 * 64 + (192 + 32) * 256 + 256 * 128 + 128
            if exp == "E3_CPAR":
                macs += 32 * 32 + 32 * G + D
            elif exp != "E2":
                macs += (D + 32) * 64 + 64 * 32 + 2 * 32 * G + D
            head = float(np.median(ts))
            e2e = fman["extraction_seconds_total"] + cman["construction_seconds"] + head
            rd = run_dir(exp, ds, 42)
            st, mj = load_json(rd / "status.json", {}), load_json(rd / "metrics.json", {})
            ep = (mj or {}).get("epochs_trained") or 50
            res[ds][exp] = {"trainable_parameters": sum(p.numel() for p in m.trainable_parameters()),
                            "total_parameters": sum(p.numel() for p in m.parameters()),
                            "prior_buffer_bytes": int(m.pair_prior.numel() * 4) if exp != "E2" else 0,
                            "macs_per_voxel_estimate": macs, "head_seconds_median": head, "head_seconds_all": ts,
                            "head_voxels_per_second": va.n / head, "end_to_end_seconds_estimate": e2e,
                            "backbone_r2_seconds": fman["extraction_seconds_total"],
                            "context_seconds": cman["construction_seconds"],
                            "training_peak_vram_GB_seed42": st.get("gpu_peak_mem_GB"),
                            "training_seconds_seed42": st.get("train_seconds"), "epochs_seed42": ep,
                            "training_seconds_per_epoch_seed42": (st.get("train_seconds") or 0) / ep}
            log(f"[efficiency07b] {ds} {exp}: head {head:.3f}s ({va.n / head / 1e6:.1f} M voxel/s)")
            del m
        del va
        torch.cuda.empty_cache()
    save_json(A / "EFFICIENCY.json", res)
    return res


if __name__ == "__main__":
    run_all()
