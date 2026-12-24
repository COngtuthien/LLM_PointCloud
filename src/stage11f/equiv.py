"""EQUIV|ds|seed|protocol : direct Full Context vs Selective Context comparison on the cached outputs of one backbone.

Full Context (historical): context descriptors for EVERY voxel of the split (geometry cache + semantic cache, computed
  by src.stage11.context.{geometry,semantic}_scene(centres=None)); the head reads the rows of the gated candidates.
Selective Context: descriptors computed ONLY for the gated candidates (centres=candidates) with the identical helper
  functions; neighbourhood support = the KD-tree of the COMPLETE split cloud of the scene (all voxels, not only the
  candidates) and the 2 m / 5 m column statistics of the complete scene.
Levels compared (exact equality counts + max |difference|): candidate indices, the 33-NN neighbour lists, geometric
descriptors, semantic descriptors, context vector (fp16 as fed to the head), normalised struct / context, class-pair
group weights and modulated context (CPAR heads), refinement logits (CPU fp32 and the production GPU bf16 path),
KEEP/SWITCH decisions, final voxel labels, reprojected raw-point labels, mIoU / OA / mAcc / macro-F1.
The selective path is never declared equivalent from aggregate metrics: mismatch counts are reported at every level.
Equivalence is checked on CPU wherever practical; only the bf16 production head path uses the GPU when present.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from src.stage11 import context as ctxm
from src.stage11f.acc import metrics_of, acc_pred
from src.stage11f.common import (BUDGET, HEADS, OUT, PROJECT_ROOT, THRESHOLD, class_names, head_checkpoints,
                                 load_head, now, save_json)
from src.stage11f.data import Split

SPLITS = ("validation", "heldout")


def equiv_json(ds, seed, protocol):
    return OUT / "equiv" / ds / f"EQUIV__{protocol}__seed{seed}.json"


def raw_mapping(ds, split, scene):
    """raw point -> position in the split's voxel list of the scene, for every raw point whose voxel is in the split."""
    from src.datasets.dataset_info import SPLIT_HELDOUT, SPLIT_VAL
    code = {"validation": SPLIT_VAL, "heldout": SPLIT_HELDOUT}[split]
    root = PROJECT_ROOT / "datasets/processed" / ds / scene
    sp = np.load(root / "split.npy")
    idx = np.flatnonzero(sp == code)
    pos = np.full(len(sp), -1, np.int64)
    pos[idx] = np.arange(len(idx))
    r2s = np.load(root / "raw_to_sub.npy", mmap_mode="r")
    out = []
    for a in range(0, len(r2s), 10_000_000):
        m = pos[np.asarray(r2s[a:a + 10_000_000])]
        out.append(m[m >= 0])
    return np.concatenate(out)


def cmp(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return {"shape_equal": False, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    if a.dtype.kind in "fc":
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        ok = np.isfinite(d)
        return {"shape_equal": True, "elements": int(a.size), "exact_equal_elements": int((a == b).sum()),
                "exact_equal": bool(np.array_equal(a, b)), "max_abs_diff": float(d[ok].max()) if ok.any() else 0.0,
                "mean_abs_diff": float(d[ok].mean()) if ok.any() else 0.0}
    return {"shape_equal": True, "elements": int(a.size), "exact_equal_elements": int((a == b).sum()),
            "exact_equal": bool(np.array_equal(a, b)), "mismatches": int((a != b).sum())}


def merge(parts):
    """Combine per-scene cmp() dicts."""
    out = {"shape_equal": all(p.get("shape_equal", False) for p in parts),
           "elements": sum(p.get("elements", 0) for p in parts),
           "exact_equal_elements": sum(p.get("exact_equal_elements", 0) for p in parts)}
    out["exact_equal"] = all(p.get("exact_equal", False) for p in parts)
    if any("max_abs_diff" in p for p in parts):
        out["max_abs_diff"] = max(p.get("max_abs_diff", 0.0) for p in parts)
    if any("mismatches" in p for p in parts):
        out["mismatches"] = sum(p.get("mismatches", 0) for p in parts)
    return out


def full_neighbours(tree, pts, rows, n, workers):
    """Neighbour lists of `rows` as built by the FULL-context path (contiguous CHUNK blocks over every voxel)."""
    want = np.zeros(n, bool)
    want[rows] = True
    out = np.empty((len(rows), max(ctxm.cf.KS) + 1), np.int64)
    pos = np.full(n, -1, np.int64)
    pos[rows] = np.arange(len(rows))
    for s in range(0, n, ctxm.CHUNK):
        e = min(s + ctxm.CHUNK, n)
        if not want[s:e].any():
            continue
        _, other = ctxm._neighbours(tree, pts, s, e, workers)
        loc = np.flatnonzero(want[s:e])
        out[pos[s + loc]] = other[loc]
    return out


def selective_neighbours(tree, pts, rows, workers):
    parts = []
    for a in range(0, len(rows), ctxm.CHUNK):
        _, other = ctxm._neighbours_rows(tree, pts, rows[a:a + ctxm.CHUNK], workers)
        parts.append(other)
    return np.concatenate(parts) if parts else np.zeros((0, max(ctxm.cf.KS) + 1), np.int64)


def head_parts(model, s, c, t1, t2):
    """Intermediate tensors of the head (CPU fp32): normalised inputs, group weights, modulated context, logits."""
    from src.ugl_net.cpar.modulation import expand
    with torch.inference_mode():
        sn, cn = model.normalize(s, c)
        out = {"norm_struct": sn.numpy(), "norm_ctx": cn.numpy()}
        if hasattr(model, "group_weights"):
            w, _ = model.group_weights(t1, t2)
            out["group_weights"] = w.numpy()
            out["modulated_ctx"] = (cn * expand(w, model.column_group).to(cn.dtype)).numpy()
        out["logits"] = model(s, c, t1, t2).float().numpy()
    return out


def gpu_prob(model_gpu, s, c, t1, t2):
    dev = next(model_gpu.parameters()).device
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = model_gpu(s.to(dev), c.to(dev), t1.to(dev), t2.to(dev))
    return torch.sigmoid(z.float()).cpu().numpy()


def job_equiv(ds, seed, protocol, device, workers=8, log=print):
    from src.datasets.patch_dataset import SplitCloud
    names = class_names(ds)
    C = len(names)
    heads = [h for h in head_checkpoints(ds, seed) if h["path"].exists() and HEADS[h["method"]][1] is not None]
    cpu = torch.device("cpu")
    res = {"job": f"EQUIV|{ds}|{seed}|{protocol}", "dataset": ds, "seed": seed, "protocol": protocol,
           "started": now(), "gpu_production_path": device.type == "cuda", "splits": {},
           "definition": __doc__.split("\n\n")[0]}
    models = []
    for h in heads:
        mc, info = load_head(h, cpu)
        mg = load_head(h, device)[0] if device.type == "cuda" else None
        models.append((h, mc, mg, info))
    for split in SPLITS:
        D = Split(protocol, ds, seed, split, cpu, load_device_arrays=False)
        cloud = SplitCloud(ds, split)
        if cloud.scenes != D.scenes:
            raise RuntimeError("scene order mismatch")
        sel = D.sel[BUDGET]
        lv = {k: [] for k in ("candidates", "neighbours", "geometry", "semantic", "context_fp16")}
        support, t_sel_ctx = [], 0.0
        C_full, C_sel, struct = [], [], []
        for si, scene in enumerate(D.scenes):
            a, b = D.offsets[si], D.offsets[si + 1]
            pts32, tree = cloud.points[si], cloud.trees[si]
            pts = pts32.astype(np.float64)
            n = len(pts)
            # candidates: Full path = rows of the all-voxel context; Selective path = per-scene centres (pipeline code)
            cand_full = np.flatnonzero(sel[a:b])
            cand_sel = np.flatnonzero(sel)[(np.flatnonzero(sel) >= a) & (np.flatnonzero(sel) < b)] - a
            lv["candidates"].append(cmp(cand_full, cand_sel))
            nb_f = full_neighbours(tree, pts, cand_full, n, workers)
            nb_s = selective_neighbours(tree, pts, cand_sel, workers)
            lv["neighbours"].append(cmp(nb_f, nb_s))
            is_c = np.zeros(n, bool)
            is_c[cand_sel] = True
            support.append({"scene": scene, "tree_points": int(tree.n), "scene_voxels": n,
                            "candidates": int(len(cand_sel)),
                            "neighbour_slots_outside_candidate_set": float((~is_c[nb_s[:, 1:]]).mean())})
            # descriptors
            G = np.load(D.gd / f"{scene}_geo.npy", mmap_mode="r")
            S = np.load(D.sd / f"{scene}_sem.npy", mmap_mode="r")
            g_full, s_full = np.asarray(G[cand_full]), np.asarray(S[cand_full])
            lg = np.load(D.fd / f"{scene}_logits.npy")
            t3 = np.load(D.fd / f"{scene}_top3_idx.npy")
            mg = np.load(D.fd / f"{scene}_margin.npy")
            en = np.load(D.fd / f"{scene}_entropy.npy")
            t0 = time.perf_counter()
            g_sel, _ = ctxm.geometry_scene(pts32, tree, workers, centres=cand_sel)
            s_sel, _ = ctxm.semantic_scene(pts32, tree, lg, t3, mg, en, C, workers, centres=cand_sel)
            t_sel_ctx += time.perf_counter() - t0
            lv["geometry"].append(cmp(g_full, g_sel))
            lv["semantic"].append(cmp(s_full, s_sel))
            cf_ = np.concatenate([g_full, s_full], 1).astype(np.float16)
            cs_ = np.concatenate([g_sel, s_sel], 1).astype(np.float16)
            lv["context_fp16"].append(cmp(cf_, cs_))
            C_full.append(cf_)
            C_sel.append(cs_)
            F = np.load(D.fd / f"{scene}_features.npy", mmap_mode="r")
            struct.append(np.asarray(F[cand_full]))
        rows = np.flatnonzero(sel)
        cf_all, cs_all = np.concatenate(C_full), np.concatenate(C_sel)
        st = torch.from_numpy(np.concatenate(struct))
        t1 = torch.from_numpy(D.top1[rows])
        t2 = torch.from_numpy(D.top2[rows])
        entry = {"voxels": D.n, "candidates": int(len(rows)),
                 "levels": {k: merge(v) for k, v in lv.items()}, "support": support,
                 "selective_context_cpu_seconds": t_sel_ctx, "heads": []}
        raw_pos = [raw_mapping(ds, split, s) for s in D.scenes]
        acc_store = np.load(acc_pred(ds, seed, protocol, split)) if acc_pred(ds, seed, protocol, split).exists() else None
        for h, mc, mgpu, info in models:
            key = f"{h['method']}__h{h['head_seed']}"
            pf = head_parts(mc, st, torch.from_numpy(cf_all), t1, t2)
            ps = head_parts(mc, st, torch.from_numpy(cs_all), t1, t2)
            hl = {k: cmp(pf[k], ps[k]) for k in pf}
            dec_cpu = cmp(pf["logits"] > 0, ps["logits"] > 0)
            hv = {"method": h["method"], "head_seed": h["head_seed"], "levels_cpu_fp32": hl,
                  "keep_switch_cpu_fp32": dec_cpu}
            finals = {}
            if mgpu is not None:
                pr_f = gpu_prob(mgpu, st, torch.from_numpy(cf_all), t1, t2)
                pr_s = gpu_prob(mgpu, st, torch.from_numpy(cs_all), t1, t2)
                hv["probability_gpu_bf16"] = cmp(pr_f, pr_s)
                hv["keep_switch_gpu_bf16"] = cmp(pr_f > THRESHOLD, pr_s > THRESHOLD)
                sw_f, sw_s = pr_f > THRESHOLD, pr_s > THRESHOLD
            else:
                sw_f, sw_s = pf["logits"] > 0, ps["logits"] > 0
            for tag, sw in (("full", sw_f), ("selective", sw_s)):
                fin = D.top1.copy()
                fin[rows[sw]] = D.top2[rows[sw]]
                finals[tag] = fin
            hv["final_voxel_labels"] = cmp(finals["full"], finals["selective"])
            hv["final_voxel_agreement"] = float((finals["full"] == finals["selective"]).mean())
            raw_cmp, raw_n, raw_mis = [], 0, 0
            for si in range(len(D.scenes)):
                a, b = D.offsets[si], D.offsets[si + 1]
                rf, rs = finals["full"][a:b][raw_pos[si]], finals["selective"][a:b][raw_pos[si]]
                raw_n += len(rf)
                raw_mis += int((rf != rs).sum())
                raw_cmp.append(cmp(rf, rs))
            hv["raw_point_labels"] = {**merge(raw_cmp), "raw_points": raw_n, "mismatches": raw_mis,
                                      "agreement": 1.0 - raw_mis / max(raw_n, 1)}
            mf = metrics_of(D, finals["full"], names, sel)
            ms = metrics_of(D, finals["selective"], names, sel)
            hv["metrics"] = {k: {"full": mf[k], "selective": ms[k], "diff": ms[k] - mf[k]}
                             for k in ("mIoU", "OA", "mAcc", "macro_F1")}
            hv["selective_metrics"] = {k: v for k, v in ms.items() if k != "confusion_matrix"}
            hv["full_candidate_path_metrics"] = {k: v for k, v in mf.items() if k != "confusion_matrix"}
            if acc_store is not None and f"final__{key}" in acc_store.files:
                ref = acc_store[f"final__{key}"].astype(np.int64)
                hv["vs_ACC_all_voxel_batch_path"] = {
                    "full_context_candidate_batch_vs_ACC": cmp(finals["full"], ref),
                    "selective_vs_ACC": cmp(finals["selective"], ref),
                    "note": "ACC computes P(SWITCH) for every voxel in 1M-row bf16 batches (Stage 08 / HEVAL path); "
                            "the pipeline computes it for the candidates only. Differences here isolate the batch "
                            "composition, not the context scope."}
            entry["heads"].append(hv)
            log(f"EQUIV {protocol} {ds} s{seed} {split} {key}: ctx exact {entry['levels']['context_fp16']['exact_equal']}"
                f" | logits max|d| {hl['logits'].get('max_abs_diff')} | voxel agreement "
                f"{hv['final_voxel_agreement']:.6f} | raw mismatches {raw_mis}")
        res["splits"][split] = entry
    res.update(status="COMPLETED", finished=now())
    save_json(equiv_json(ds, seed, protocol), res)
    return res


# ------------------------------------------------------------------ production pipeline check (GPU, seed 42)
def pipe_json(ds, protocol):
    return OUT / "equiv" / ds / f"EQUIVPIPE__{protocol}__seed42.json"


def job_equiv_pipe(ds, protocol, device, log=print):
    """In-memory production pipeline (src.stage11f.pipe.Family) on the clean validation and held-out clouds: ONE backbone
    pass, then LG-CPAR Full Context and LG-CPAR Selective Context from the same backbone arrays. Also compares the
    pipeline's backbone outputs with the protocol's cache (the cache-based ACC results)."""
    from src.datasets.patch_dataset import SplitCloud
    from src.stage11f.pipe import Family
    names = class_names(ds)
    fam = Family(ds, device, heads=("LG",))
    res = {"job": f"EQUIVPIPE|{ds}|{protocol}", "dataset": ds, "seed": 42, "protocol": protocol, "started": now(),
           "splits": {}}
    for split in SPLITS:
        cloud = SplitCloud(ds, split)
        arrs, binfo = fam.bb.run(cloud, protocol, tap=True)
        D = Split(protocol, ds, 42, split, torch.device("cpu"), load_device_arrays=False)
        bb = {"top1": [], "logits": [], "features": []}
        for s in D.scenes:
            c1 = np.load(D.fd / f"{s}_top3_idx.npy")[:, 0]
            bb["top1"].append(cmp(arrs[s]["top3_idx"][:, 0], c1))
            bb["logits"].append(cmp(arrs[s]["logits"], np.load(D.fd / f"{s}_logits.npy")))
            bb["features"].append(cmp(arrs[s]["features"].astype(np.float32),
                                      np.load(D.fd / f"{s}_features.npy").astype(np.float32)))
        T_f, T_s = {}, {}
        fin_f, aux_f = fam.refine(cloud, arrs, "LG_FULL", T_f)
        fin_s, aux_s = fam.refine(cloud, arrs, "LG_SEL", T_s)
        raw_n = raw_mis = 0
        for si, s in enumerate(D.scenes):
            a, b = D.offsets[si], D.offsets[si + 1]
            pos = raw_mapping(ds, split, s)
            raw_n += len(pos)
            raw_mis += int((fin_f[a:b][pos] != fin_s[a:b][pos]).sum())
        mf = metrics_of(D, fin_f, names, aux_f["sel"])
        ms = metrics_of(D, fin_s, names, aux_s["sel"])
        acc_p = acc_pred(ds, 42, protocol, split)
        vs_acc = None
        if acc_p.exists():
            z = np.load(acc_p)
            if "final__LG__h42" in z.files:
                ref = z["final__LG__h42"].astype(np.int64)
                vs_acc = {"pipeline_full_vs_ACC": cmp(fin_f, ref), "pipeline_selective_vs_ACC": cmp(fin_s, ref),
                          "pipeline_E0_vs_cache_E0": cmp(np.concatenate([arrs[s]["top3_idx"][:, 0] for s in D.scenes])
                                                         .astype(np.int64), z["top3"][:, 0].astype(np.int64))}
        res["splits"][split] = {
            "voxels": D.n, "backbone_info": binfo, "backbone_vs_cache": {k: merge(v) for k, v in bb.items()},
            "candidates": cmp(aux_f["candidates"], aux_s["candidates"]),
            "switch_probability": cmp(aux_f["prob"], aux_s["prob"]),
            "keep_switch": cmp(aux_f["prob"] > THRESHOLD, aux_s["prob"] > THRESHOLD),
            "final_voxel_labels": cmp(fin_f, fin_s), "final_voxel_agreement": float((fin_f == fin_s).mean()),
            "raw_point_labels": {"raw_points": raw_n, "mismatches": raw_mis, "agreement": 1 - raw_mis / max(raw_n, 1)},
            "metrics": {k: {"full": mf[k], "selective": ms[k], "diff": ms[k] - mf[k]}
                        for k in ("mIoU", "OA", "mAcc", "macro_F1")},
            "context_rows": {"full": T_f["context_rows"], "selective": T_s["context_rows"]},
            "uncontrolled_seconds": {"full_context": T_f["context_s"], "selective_context": T_s["context_s"],
                                     "note": "single run inside a verification job (not a controlled timing)"},
            "vs_ACC": vs_acc}
        log(f"EQUIVPIPE {protocol} {ds} {split}: voxel agreement {res['splits'][split]['final_voxel_agreement']:.6f} "
            f"raw mismatches {raw_mis}; backbone top-1 vs cache mismatches "
            f"{res['splits'][split]['backbone_vs_cache']['top1'].get('mismatches')}")
        del arrs, cloud, D
    res.update(status="COMPLETED", finished=now())
    save_json(pipe_json(ds, protocol), res)
    return res
