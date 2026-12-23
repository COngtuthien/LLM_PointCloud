"""Stage 11 context descriptors = the historical Stage 05 descriptors (src/ugl_net/context_features.py), computed with
the unchanged helper functions (geometry_chunk, column_features, semantic_chunk) and the identical neighbour
construction (split-restricted KD-tree, k = 33 incl. centre, centre moved first). Split into two parts:

  geometric (36 columns: k=16/k=32 covariance descriptors + 2 m / 5 m column features) - depends only on the XYZ of the
      split cloud, so it is computed ONCE per (dataset, split) and shared by every backbone / seed;
  semantic (30 Toronto / 32 Paris columns) - depends on the frozen backbone's probabilities, computed per backbone.

concat(geometric, semantic) is column-for-column the historical `<scene>_context.npy` (verified in the audit against
the historical PointNet++ caches). Ground-truth labels are never read.
"""
from __future__ import annotations

import time

import numpy as np

from src.ugl_net import context_features as cf

CHUNK = cf.CHUNK


def _neighbours(tree, pts, s, e, workers):
    kmax = max(cf.KS) + 1
    centre = np.arange(s, e)
    _, nb = tree.query(pts[s:e], k=min(kmax, len(pts)), workers=workers)
    nb = np.asarray(nb).reshape(e - s, -1)
    if nb.shape[1] < kmax:
        nb = np.concatenate([nb, np.repeat(centre[:, None], kmax - nb.shape[1], 1)], 1)
    is_c = nb == centre[:, None]
    has_c = is_c.any(1)
    first_c = np.where(has_c, is_c.argmax(1), 0)
    other = nb.copy()
    row = np.arange(e - s)
    other[row, first_c] = nb[:, 0]
    other[:, 0] = centre
    return centre, other


def geometry_scene(pts32, tree, workers=8, centres=None):
    """(n, 36) float32 geometric descriptors; non-finite values replaced by 0 (count returned)."""
    pts = pts32.astype(np.float64)
    n = len(pts)
    col = cf.column_features(pts)
    rows = np.arange(n) if centres is None else np.asarray(centres)
    out = np.empty((len(rows), 2 * 16 + 4), np.float32)
    if centres is None:
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            centre, other = _neighbours(tree, pts, s, e, workers)
            out[s:e] = np.concatenate([cf.geometry_chunk(pts, other[:, :k], centre) for k in cf.KS] + [col[s:e]], 1)
    else:
        out[:] = _geometry_rows(pts, tree, rows, col, workers)
    bad = ~np.isfinite(out)
    out[bad] = 0.0
    return out, int(bad.sum())


def _geometry_rows(pts, tree, rows, col, workers):
    res = []
    for a in range(0, len(rows), CHUNK):
        r = rows[a:a + CHUNK]
        centre, other = _neighbours_rows(tree, pts, r, workers)
        res.append(np.concatenate([cf.geometry_chunk(pts, other[:, :k], centre) for k in cf.KS] + [col[r]], 1))
    return np.concatenate(res) if res else np.zeros((0, 36), np.float32)


def _neighbours_rows(tree, pts, rows, workers):
    kmax = max(cf.KS) + 1
    _, nb = tree.query(pts[rows], k=min(kmax, len(pts)), workers=workers)
    nb = np.asarray(nb).reshape(len(rows), -1)
    if nb.shape[1] < kmax:
        nb = np.concatenate([nb, np.repeat(rows[:, None], kmax - nb.shape[1], 1)], 1)
    is_c = nb == rows[:, None]
    has_c = is_c.any(1)
    first_c = np.where(has_c, is_c.argmax(1), 0)
    other = nb.copy()
    rr = np.arange(len(rows))
    other[rr, first_c] = nb[:, 0]
    other[:, 0] = rows
    return rows, other


def semantic_scene(pts32, tree, logits, top3, margin, entropy, C, workers=8, centres=None):
    """(n_rows, S) float32 semantic descriptors from the frozen backbone's logits (historical recipe)."""
    pts = pts32.astype(np.float64)
    lg = np.asarray(logits, np.float32)
    z = lg - lg.max(1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(1, keepdims=True)
    pred = top3[:, 0]
    margin = np.asarray(margin).astype(np.float32)
    ent_norm = np.asarray(entropy).astype(np.float32) / np.log(C)
    n = len(pts)
    rows = np.arange(n) if centres is None else np.asarray(centres)
    parts = []
    for a in range(0, len(rows), CHUNK):
        if centres is None:
            e = min(a + CHUNK, n)
            centre, other = _neighbours(tree, pts, a, e, workers)
        else:
            centre, other = _neighbours_rows(tree, pts, rows[a:a + CHUNK], workers)
        parts.append(cf.semantic_chunk(P, pred, top3, margin, ent_norm, other[:, 1:], centre, C))
    out = np.concatenate(parts) if parts else np.zeros((0, 0), np.float32)
    bad = ~np.isfinite(out)
    out[bad] = 0.0
    return out, int(bad.sum())


def full_context_scene(pts32, tree, arr, C, workers=8):
    """Historical single-pass equivalent (used for verification and for in-memory corrupted clouds)."""
    t = time.perf_counter()
    g, ng = geometry_scene(pts32, tree, workers)
    tg = time.perf_counter() - t
    t = time.perf_counter()
    s, ns = semantic_scene(pts32, tree, arr["logits"], arr["top3_idx"], arr["margin"], arr["entropy"], C, workers)
    return np.concatenate([g, s], 1), {"geometry_seconds": tg, "semantic_seconds": time.perf_counter() - t,
                                       "nonfinite_replaced": ng + ns}
