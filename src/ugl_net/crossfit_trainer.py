"""Stage 06D — E2-CrossFit trainer. Runs the UNCHANGED historical trainer (src/ugl_net/trainer.Run) with three
substitutions, all restricted to the permitted training region (original training split minus pilot tiles and buffer):
  * training pool  : original 10 % gate (ranks over the FULL split, as historical) AND not pilot AND not buffer;
  * class weights  : preprocess.py formula over permitted labelled voxels (partition summary);
  * normalisation  : feature/context mean/std over permitted training voxels (labels not used).
Validation, checkpoint selection (validation mIoU, 5 % budget) and the seed-42 initialisation are unchanged.
Usage: python -m src.ugl_net.crossfit_trainer --dataset Toronto3D [--smoke]
"""
from __future__ import annotations

import argparse
import contextlib
import shutil

import numpy as np

from src.ugl_net import dataset as dmod
from src.ugl_net import trainer as tmod
from src.ugl_net.common import OUT, load_json, save_json, sha256_file
from src.ugl_net.spatial_pilot_partition import load_partition

EXP = "E2_CrossFit"
NORM06 = OUT / "stage06d" / "normalization"


def permitted_mask(ds):
    P = load_partition(ds)
    return ~(P["pilot"] | P["buffer"]), P


def crossfit_normalization(ds, allowed):
    p = NORM06 / f"{ds}.npz"
    if not p.exists():
        fman, cman = dmod._scene_files(ds, "train")
        fd, cd = dmod.fc.cache_dir(ds, "train"), dmod.cf.cache_dir(ds, "train")
        off = np.concatenate([[0], np.cumsum(fman["sizes"])]).astype(np.int64)
        D = len(cman["feature_names"])
        s1, s2, c1, c2, n = np.zeros(128), np.zeros(128), np.zeros(D), np.zeros(D), 0
        for i, s in enumerate(fman["scenes"]):
            F = np.load(fd / f"{s}_features.npy", mmap_mode="r")
            X = np.load(cd / f"{s}_context.npy", mmap_mode="r")
            m = allowed[off[i]:off[i + 1]]
            for a in range(0, len(F), dmod.ROW_CHUNK):
                k = m[a:a + dmod.ROW_CHUNK]
                f = np.asarray(F[a:a + dmod.ROW_CHUNK], np.float64)[k]
                x = np.asarray(X[a:a + dmod.ROW_CHUNK], np.float64)[k]
                s1 += f.sum(0); s2 += (f * f).sum(0); c1 += x.sum(0); c2 += (x * x).sum(0); n += len(f)  # noqa: E702
        sm, cm = s1 / n, c1 / n
        ss = np.sqrt(np.maximum(s2 / n - sm ** 2, 0)) + 1e-6
        cs = np.sqrt(np.maximum(c2 / n - cm ** 2, 0)) + 1e-6
        NORM06.mkdir(parents=True, exist_ok=True)
        np.savez(p, struct_mean=sm.astype(np.float32), struct_std=ss.astype(np.float32),
                 ctx_mean=cm.astype(np.float32), ctx_std=cs.astype(np.float32))
        save_json(p.with_suffix(".json"), {"dataset": ds, "n_voxels": int(n), "region": "train minus pilot minus buffer",
                                           "npz_sha256": sha256_file(p)})
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    d["sha256"] = sha256_file(p)
    return d


@contextlib.contextmanager
def patched(ds):
    allowed, P = permitted_mask(ds)
    w = P["class_weights"].tolist()
    orig = (dmod.select, tmod.load_class_weights, tmod.load_normalization)
    audit = {}

    def sel(rank, off, b):            # only CachedSplit(train, pool=0.10) calls select during setup
        m = orig[0](rank, off, b)
        if len(m) == len(allowed):
            audit["original_pool_unlabelled_included"] = int(m.sum())
            m = m & allowed
            audit["after_exclusion"] = int(m.sum())
        return m
    dmod.select = sel
    tmod.load_class_weights = lambda d: w
    tmod.load_normalization = lambda d: crossfit_normalization(d, allowed)
    try:
        yield audit
    finally:
        dmod.select, tmod.load_class_weights, tmod.load_normalization = orig


def run(ds, device="cuda", smoke=False):
    rd = (OUT / "_smoke" / EXP / ds / "seed42") if smoke else None
    with patched(ds) as audit:
        r = tmod.Run(EXP, ds, 42, device, smoke=smoke, rd=rd)
        res = r.execute()
        if not hasattr(r, "tr"):        # ALREADY_COMPLETE: data not reloaded; the audit of the training run stands
            prev = load_json(r.rd / "crossfit_isolation_audit.json")
            if prev is None:
                raise RuntimeError("completed run without an isolation audit")
            return res, prev
        allowed, P = permitted_mask(ds)
        pi = r.tr.pool_index
        audit.update(pool_index_n=int(len(pi)), pool_in_pilot=int(P["pilot"][pi].sum()),
                     pool_in_buffer=int(P["buffer"][pi].sum()), pool_outside_original=int((~P["original_pool"][pi]).sum()),
                     pool_equals_crossfit_pool=bool(smoke or np.array_equal(np.flatnonzero(P["crossfit_pool"]), pi)))
        save_json(r.rd / "crossfit_isolation_audit.json", audit)
    lp = r.rd / "checkpoints/last.pth"
    if lp.exists() and not smoke:
        shutil.copy2(lp, r.rd / "checkpoints/final_budget.pth")
    return res, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    print(run(a.dataset, a.device, a.smoke))


if __name__ == "__main__":
    main()
