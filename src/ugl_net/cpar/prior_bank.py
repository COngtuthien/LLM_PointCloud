"""Class-pair prior banks (neutral / rule / llm): ordinal ratings 0-4 per (unordered pair, feature group) -> centred,
bounded prior vectors, identical transform for every bank:

    v = (r - 2) / 2 ;  v = v - mean_g(v) ;  p = v / max(1, max_g |v|)

All-equal ratings (e.g. the neutral rating 2 everywhere) give the zero vector. The bank is stored as a symmetric
(C, C, G) tensor (diagonal = 0, never used because top-1 != top-2) so that the prior is invariant under candidate-order
reversal while the KEEP/SWITCH direction stays encoded by the ordered candidate embeddings.

Ratings are prior relevance ASSUMPTIONS, not measured feature importances, probabilities or effect sizes.
"""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from src.ugl_net.cpar.feature_groups import G, GROUP_IDS

NEUTRAL_RATING = 2
BANK_VERSION = "cpar_prior_bank_v1"


def pair_id(a: str, b: str, class_list) -> str:
    """Unordered pair id in taxonomy order, e.g. Building__Fence."""
    ia, ib = class_list.index(a), class_list.index(b)
    if ia == ib:
        raise ValueError("a pair needs two different classes")
    x, y = (a, b) if ia < ib else (b, a)
    return f"{x}__{y}"


def all_pairs(class_list):
    return [f"{a}__{b}" for a, b in combinations(class_list, 2)]


def ratings_to_prior(r) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    if r.shape[-1] != G or not np.all(np.isfinite(r)) or r.min() < 0 or r.max() > 4:
        raise ValueError("ratings must be finite values in [0, 4] for every group")
    v = (r - 2.0) / 2.0
    v = v - v.mean(-1, keepdims=True)
    m = np.maximum(1.0, np.abs(v).max(-1, keepdims=True))
    return (v / m).astype(np.float32)


def make_bank(kind: str, ds: str, class_list, ratings: dict, meta=None, fallback_pairs=()) -> dict:
    """ratings: pair_id -> [G ints] (every unordered pair required)."""
    pairs = all_pairs(class_list)
    missing = [p for p in pairs if p not in ratings]
    extra = [p for p in ratings if p not in pairs]
    if missing or extra:
        raise ValueError(f"{ds}/{kind}: missing {missing[:3]} extra {extra[:3]}")
    entries = {}
    for p in pairs:
        r = [int(x) for x in ratings[p]]
        if len(r) != G or any(not 0 <= x <= 4 for x in r):
            raise ValueError(f"{p}: invalid ratings {r}")
        entries[p] = {"ratings": r, "prior": [round(float(x), 6) for x in ratings_to_prior(r)],
                      "fallback": p in fallback_pairs}
    b = {"bank_version": BANK_VERSION, "kind": kind, "dataset": ds, "classes": list(class_list), "group_ids": GROUP_IDS,
         "n_pairs": len(pairs), "transform": "v=(r-2)/2; v-=mean_g v; p=v/max(1,max|v|)", "entries": entries,
         "n_fallback": int(sum(e["fallback"] for e in entries.values())), "meta": meta or {}}
    b["content_sha256"] = content_hash(b)
    return b


def content_hash(b: dict) -> str:
    core = {"kind": b["kind"], "dataset": b["dataset"], "classes": b["classes"], "group_ids": b["group_ids"],
            "ratings": {p: e["ratings"] for p, e in sorted(b["entries"].items())}}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def neutral_bank(ds, class_list):
    return make_bank("neutral", ds, class_list, {p: [NEUTRAL_RATING] * G for p in all_pairs(class_list)},
                     meta={"note": "all ratings 2 -> zero prior (E3-CPAR)"})


def to_tensor(b: dict) -> np.ndarray:
    """(C, C, G) symmetric float32 prior tensor; diagonal zeros."""
    cl = b["classes"]
    C = len(cl)
    T = np.zeros((C, C, G), np.float32)
    for p, e in b["entries"].items():
        a, c = p.split("__")
        i, j = cl.index(a), cl.index(c)
        T[i, j] = T[j, i] = np.asarray(e["prior"], np.float32)
    return T


def save_bank(b: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(b, indent=1, sort_keys=True))
    tmp.replace(path)


def load_bank(path: Path) -> dict:
    b = json.loads(Path(path).read_text())
    if content_hash(b) != b["content_sha256"]:
        raise ValueError(f"{path}: bank content hash mismatch")
    for p, e in b["entries"].items():
        if not np.allclose(ratings_to_prior(e["ratings"]), e["prior"], atol=1e-6):
            raise ValueError(f"{path}: prior of {p} inconsistent with its ratings")
    return b


def shuffled(b: dict, seed: int) -> dict:
    """Deterministic pair->vector permutation (bank vectors and distribution preserved; mapping destroyed)."""
    pairs = sorted(b["entries"])
    perm = np.random.default_rng(seed).permutation(len(pairs))
    rat = {p: b["entries"][pairs[perm[i]]]["ratings"] for i, p in enumerate(pairs)}
    out = make_bank(b["kind"] + "_shuffled", b["dataset"], b["classes"], rat,
                    meta={"shuffle_seed": seed, "source_sha256": b["content_sha256"]})
    out["meta"]["fixed_points"] = int(sum(perm[i] == i for i in range(len(pairs))))
    return out
