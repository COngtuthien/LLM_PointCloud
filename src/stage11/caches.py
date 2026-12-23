"""Stage 11 caches (outputs/stage11/...), one set per (backbone, dataset, seed):

  caches/<arch>/<ds>/seed<s>/features/<split>/<scene>_<field>.npy   historical schema (ugl_feature_cache_v1 fields)
                                                                     with features of the backbone's native dimension
  caches/<arch>/<ds>/seed<s>/semantic/<split>/<scene>_sem.npy        semantic context descriptors (backbone-specific)
  geometry/<ds>/<split>/<scene>_geo.npy                              geometric context descriptors (shared)
  caches/<arch>/<ds>/seed<s>/normalization.npz                       TRAINING-split mean/std (struct native D, context)

`S11CachedSplit` = src.ugl_net.dataset.CachedSplit with (a) the structural dimension taken from the cache manifest and
(b) the context read as concat(geometry, semantic). Everything else (pool rule, margin ranks, uint8 top-3 order,
raw-point count matrix) is the historical code.
"""
from __future__ import annotations

import shutil
import time

import numpy as np
import torch

from src.datasets.patch_dataset import SplitCloud
from src.stage11 import context as ctxm
from src.stage11.common import (OUT11, cache_root, class_names, load_json, now, save_json, sha256_file, sha256_text)
from src.ugl_net.context_features import feature_names
from src.ugl_net.uncertainty_gate import scene_ranks, select

FIELDS = ["features", "logits", "top3_idx", "top3_prob", "margin", "entropy", "direct_count", "sub_index", "labels"]
SCHEMA_F = "s11_feature_cache_v1"
SCHEMA_G = "s11_geometry_cache_v1"
SCHEMA_S = "s11_semantic_cache_v1"
ROW_CHUNK = 1_000_000


def feat_dir(arch, ds, seed, split):
    return cache_root(arch, ds, seed) / "features" / split


def sem_dir(arch, ds, seed, split):
    return cache_root(arch, ds, seed) / "semantic" / split


def geo_dir(ds, split):
    return OUT11 / "geometry" / ds / split


def norm_path(arch, ds, seed):
    return cache_root(arch, ds, seed) / "normalization.npz"


def complete(d, schema):
    m = load_json(d / "manifest.json")
    return bool(m and m.get("complete") and m.get("schema") == schema)


def _commit(part, final, man):
    save_json(part / "manifest.json", man)
    if final.exists():
        shutil.rmtree(final)
    part.rename(final)


def save_feature_arrays(d, ds, split, scenes_arrays, info, meta):
    part = d.with_name(d.name + ".partial")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    sizes, scenes = [], []
    dims = None
    for scene, arr in scenes_arrays.items():
        for k in FIELDS:
            np.save(part / f"{scene}_{k}.npy", arr[k])
        scenes.append(scene)
        sizes.append(int(len(arr["logits"])))
        dims = int(arr["features"].shape[1])
    man = {"schema": SCHEMA_F, "dataset": ds, "split": split, "scenes": scenes, "sizes": sizes,
           "num_classes": len(class_names(ds)), "class_names": class_names(ds), "feature_dim": dims, "fields": FIELDS,
           "complete": True, "extraction": info, **meta,
           "inference_config_hash": sha256_text(repr(sorted((k, str(v)) for k, v in meta.items()))),
           "extraction_seconds_total": info.get("total_seconds"),
           "disk_bytes": sum(f.stat().st_size for f in part.iterdir()), "created": now(),
           "note": "labels = voxel majority ground truth for SUPERVISION/EVALUATION only (never a model input)"}
    _commit(part, d, man)
    return man


def load_feature_split(d):
    man = load_json(d / "manifest.json")
    if not man or not man.get("complete"):
        raise FileNotFoundError(d)
    return man


def build_geometry(ds, split, workers=8, log=print):
    d = geo_dir(ds, split)
    if complete(d, SCHEMA_G):
        return load_json(d / "manifest.json")
    cloud = SplitCloud(ds, split)
    part = d.with_name(d.name + ".partial")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    info, t0 = {}, time.time()
    for si, scene in enumerate(cloud.scenes):
        ts = time.time()
        g, nb = ctxm.geometry_scene(cloud.points[si], cloud.trees[si], workers)
        np.save(part / f"{scene}_geo.npy", g)
        info[scene] = {"n_voxels": int(len(g)), "seconds": time.time() - ts, "nonfinite_replaced": nb}
        log(f"[geometry] {ds}/{split}/{scene}: {len(g)} voxels {time.time() - ts:.0f}s")
    gn, _ = feature_names(len(class_names(ds)), class_names(ds))
    man = {"schema": SCHEMA_G, "dataset": ds, "split": split, "scenes": cloud.scenes,
           "sizes": [int(x) for x in cloud.sizes], "feature_names": gn, "uses_ground_truth": False,
           "split_restricted": True, "complete": True, "scene_info": info, "construction_seconds": time.time() - t0,
           "sub_index_sha256": [sha256_bytes(ix) for ix in cloud.index], "created": now()}
    _commit(part, d, man)
    return man


def sha256_bytes(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def build_semantic(arch, ds, seed, split, workers=8, log=print):
    d = sem_dir(arch, ds, seed, split)
    if complete(d, SCHEMA_S):
        return load_json(d / "manifest.json")
    fd = feat_dir(arch, ds, seed, split)
    fman = load_feature_split(fd)
    C = len(class_names(ds))
    cloud = SplitCloud(ds, split)
    if cloud.scenes != fman["scenes"]:
        raise RuntimeError("scene order differs between SplitCloud and feature cache")
    part = d.with_name(d.name + ".partial")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    info, t0 = {}, time.time()
    for si, scene in enumerate(cloud.scenes):
        ts = time.time()
        if not np.array_equal(np.load(fd / f"{scene}_sub_index.npy"), cloud.index[si]):
            raise RuntimeError(f"{scene}: voxel order mismatch")
        s, nb = ctxm.semantic_scene(cloud.points[si], cloud.trees[si], np.load(fd / f"{scene}_logits.npy"),
                                    np.load(fd / f"{scene}_top3_idx.npy"), np.load(fd / f"{scene}_margin.npy"),
                                    np.load(fd / f"{scene}_entropy.npy"), C, workers)
        np.save(part / f"{scene}_sem.npy", s)
        info[scene] = {"n_voxels": int(len(s)), "seconds": time.time() - ts, "nonfinite_replaced": nb}
        log(f"[semantic] {arch} {ds}/{split}/{scene}: {time.time() - ts:.0f}s")
    _, sn = feature_names(C, class_names(ds))
    man = {"schema": SCHEMA_S, "dataset": ds, "split": split, "arch": arch, "seed": seed, "scenes": cloud.scenes,
           "sizes": [int(x) for x in cloud.sizes], "feature_names": sn, "uses_ground_truth": False,
           "source_feature_cache_created": fman["created"], "complete": True, "scene_info": info,
           "construction_seconds": time.time() - t0, "created": now(),
           "disk_bytes": sum(f.stat().st_size for f in part.iterdir())}
    _commit(part, d, man)
    return man


def compute_normalization(arch, ds, seed, force=False):
    p = norm_path(arch, ds, seed)
    if p.exists() and not force:
        return load_normalization(arch, ds, seed)
    fd, sd, gd = feat_dir(arch, ds, seed, "train"), sem_dir(arch, ds, seed, "train"), geo_dir(ds, "train")
    fman = load_feature_split(fd)
    D = fman["feature_dim"]
    acc = None
    for s in fman["scenes"]:
        F = np.load(fd / f"{s}_features.npy", mmap_mode="r")
        G = np.load(gd / f"{s}_geo.npy", mmap_mode="r")
        S = np.load(sd / f"{s}_sem.npy", mmap_mode="r")
        if acc is None:
            K = G.shape[1] + S.shape[1]
            acc = {"s1": np.zeros(D), "s2": np.zeros(D), "c1": np.zeros(K), "c2": np.zeros(K), "n": 0}
        for a in range(0, len(F), ROW_CHUNK):
            f = np.asarray(F[a:a + ROW_CHUNK], np.float64)
            x = np.concatenate([np.asarray(G[a:a + ROW_CHUNK]), np.asarray(S[a:a + ROW_CHUNK])], 1).astype(np.float64)
            acc["s1"] += f.sum(0)
            acc["s2"] += (f * f).sum(0)
            acc["c1"] += x.sum(0)
            acc["c2"] += (x * x).sum(0)
            acc["n"] += len(f)
    n = acc["n"]
    sm = acc["s1"] / n
    ss = np.sqrt(np.maximum(acc["s2"] / n - sm ** 2, 0)) + 1e-6
    cm = acc["c1"] / n
    cs = np.sqrt(np.maximum(acc["c2"] / n - cm ** 2, 0)) + 1e-6
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, struct_mean=sm.astype(np.float32), struct_std=ss.astype(np.float32), ctx_mean=cm.astype(np.float32),
             ctx_std=cs.astype(np.float32))
    save_json(p.with_suffix(".json"), {"arch": arch, "dataset": ds, "seed": seed, "split": "train", "n_voxels": n,
                                       "struct_dim": D, "ctx_dim": int(len(cm)), "eps_std": 1e-6,
                                       "npz_sha256": sha256_file(p), "recipe": "src/ugl_net/dataset.compute_normalization",
                                       "note": "TRAINING split only; applied unchanged to validation / held-out",
                                       "created": now()})
    return load_normalization(arch, ds, seed)


def load_normalization(arch, ds, seed):
    p = norm_path(arch, ds, seed)
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    d["sha256"] = sha256_file(p)
    return d


class S11CachedSplit:
    """Historical CachedSplit semantics on Stage 11 caches. pool: 'all' | budget float."""

    def __init__(self, arch, ds, seed, split, device, pool="all", with_counts=False, max_rows=None):
        from src.analysis.common import voxel_counts
        fd, sd, gd = feat_dir(arch, ds, seed, split), sem_dir(arch, ds, seed, split), geo_dir(ds, split)
        fman = load_feature_split(fd)
        sman, gman = load_json(sd / "manifest.json"), load_json(gd / "manifest.json")
        if not (sman and gman and sman.get("complete") and gman.get("complete")):
            raise RuntimeError(f"incomplete context caches for {arch}/{ds}/seed{seed}/{split}")
        if not (fman["scenes"] == sman["scenes"] == gman["scenes"] and fman["sizes"] == sman["sizes"] == gman["sizes"]):
            raise RuntimeError("feature / context cache mismatch")
        self.ds, self.split, self.device = ds, split, device
        self.scenes, self.C = fman["scenes"], fman["num_classes"]
        self.struct_dim = int(fman["feature_dim"])
        self.feature_names = gman["feature_names"] + sman["feature_names"]
        self.ctx_dim = len(self.feature_names)
        margin = np.concatenate([np.load(fd / f"{s}_margin.npy") for s in self.scenes])
        offsets = np.concatenate([[0], np.cumsum(fman["sizes"])]).astype(np.int64)
        labels = np.concatenate([np.load(fd / f"{s}_labels.npy") for s in self.scenes])
        self.rank = scene_ranks(margin, offsets)
        keep = np.ones(len(margin), bool) if pool == "all" else select(self.rank, offsets, float(pool))
        if split == "train":
            keep &= labels != 255
        if max_rows is not None:
            lim = np.zeros(len(keep), bool)
            for s, e in zip(offsets[:-1], offsets[1:]):
                lim[s:min(e, s + max_rows)] = True
            keep &= lim
        self.pool_index = np.flatnonzero(keep)
        self.offsets_full = offsets
        n = len(self.pool_index)
        self.n = n
        self.struct = torch.empty(n, self.struct_dim, dtype=torch.float16, device=device)
        self.ctx = torch.empty(n, self.ctx_dim, dtype=torch.float16, device=device)
        pos, top3_parts = 0, []
        for si, s in enumerate(self.scenes):
            a, b = offsets[si], offsets[si + 1]
            loc = self.pool_index[(self.pool_index >= a) & (self.pool_index < b)] - a
            F = np.load(fd / f"{s}_features.npy", mmap_mode="r")
            G = np.load(gd / f"{s}_geo.npy", mmap_mode="r")
            S = np.load(sd / f"{s}_sem.npy", mmap_mode="r")
            for c0 in range(0, len(loc), ROW_CHUNK):
                li = loc[c0:c0 + ROW_CHUNK]
                m = len(li)
                self.struct[pos:pos + m] = torch.from_numpy(np.ascontiguousarray(F[li])).to(device)
                X = np.concatenate([np.asarray(G[li]), np.asarray(S[li])], 1)
                self.ctx[pos:pos + m] = torch.from_numpy(X.astype(np.float16)).to(device)
                pos += m
            top3_parts.append(np.load(fd / f"{s}_top3_idx.npy")[loc])
        top3 = np.concatenate(top3_parts).astype(np.int64)
        self.top3_np = top3
        self.top1 = torch.from_numpy(top3[:, 0]).to(device)
        self.top2 = torch.from_numpy(top3[:, 1]).to(device)
        self.labels_np = labels[self.pool_index]
        self.labels = torch.from_numpy(self.labels_np.astype(np.int64)).to(device)
        self.margin_np = margin[self.pool_index]
        self.scene_id = np.searchsorted(offsets, self.pool_index, side="right") - 1
        if with_counts:
            if pool != "all" or max_rows is not None:
                raise ValueError("raw-point counts are only attached to the complete split")
            Ws = []
            for s in self.scenes:
                vc = voxel_counts(ds, split, s)
                if not np.array_equal(vc["index"], np.load(fd / f"{s}_sub_index.npy")):
                    raise RuntimeError(f"{ds}/{split}/{s}: raw-count voxel order mismatch")
                Ws.append(vc["W"])
            self.W = np.concatenate(Ws)
        self.created = now()

    def nbytes_device(self):
        return self.struct.numel() * 2 + self.ctx.numel() * 2 + 3 * self.n * 8

    def batch(self, idx):
        return self.struct[idx], self.ctx[idx], self.top1[idx], self.top2[idx], self.labels[idx]


def estimate_bytes(arch, ds, seed, split, pool_fraction=1.0, ctx_dim=70):
    man = load_json(feat_dir(arch, ds, seed, split) / "manifest.json")
    n = sum(man["sizes"]) * pool_fraction
    return int(n * (man["feature_dim"] * 2 + ctx_dim * 2 + 3 * 8))
