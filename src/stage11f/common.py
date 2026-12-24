"""Stage 11F constants, paths and helpers.

Independent namespace (outputs/stage11f, results/stage11f, research_logs/stage11f). Every Stage 00-11 artifact is a
read-only input: checkpoints are opened read-only, Stage 11 multipass caches are only read, no historical result file is
rewritten. No training, no LLM call (the LG-CPAR prior is the frozen buffer stored in the head checkpoint).

Protocols
  SP  single-pass coverage inference = the existing baseline procedure (src/training/trainer.py::Experiment.infer:
      CoveragePatches M=16,384 / N=4,096 of the run's frozen config, one random N-subset per block, NN propagation of
      the N predictions to the M block voxels, mean over overlapping blocks). Features = the same propagation applied to
      the fp1 tap (src/stage11/backbones.extract_native, Stage 11C procedure for the native protocol of a backbone).
  MP  frozen Stage 03 multipass_r2 (historical E0 protocol; Stage 11 caches, bit-identical to the historical caches for
      seed 42).
The refinement heads were trained on MP-derived features. Applying them to SP features is an INFERENCE-ONLY TRANSFER
experiment (possible distribution shift); every head, threshold, gate budget and normalisation buffer is unchanged.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from src.stage11.common import (ARCH_LABEL, CLASSIC, DATASETS_, DS_LABEL, ENV_S09, MODERN, OUT11, PROJECT_ROOT,  # noqa
                                class_names, gpu_snapshot, historical_head_dir, jsonable, load_json, now, rel,
                                save_json, sha256_file, state_hash, timer)

STAGE = "stage11f"
OUT = PROJECT_ROOT / "outputs/stage11f"
RES = PROJECT_ROOT / "results/stage11f"
LOG = PROJECT_ROOT / "research_logs/stage11f"
TMUX = "lidar_Stage11F"

SEEDS = [42, 123, 2027]
PROTOCOLS = ["SP", "MP"]
PROTO_LABEL = {"SP": "single-pass", "MP": "multipass_r2"}
PREV_ARCHS = ["PointNet2_MSG", "DGCNN", "RandLANet", "KPConv", "PTv3", "LitePT"]

# refinement family (labels used in every table)
REF_METHODS = ["E0", "E1", "E2", "E3_CPAR", "LG_FULL", "LG_SEL"]
METHOD_LABEL = {"E0": "E0 (PointNet++ reference)", "E1": "E1 Context Refinement", "E2": "E2 Uncertainty-Guided",
                "E3_CPAR": "E3-CPAR Neutral Prior", "LG_FULL": "LG-CPAR Full Context",
                "LG_SEL": "LG-CPAR Selective Context"}
# head experiment directory + gate budget (None = every voxel, E1 canonical operating mode "all")
HEADS = {"E1": ("E1", None), "E2": ("E2", 0.05), "E3_CPAR": ("E3_CPAR", 0.05), "LG": ("E4_LG_CPAR", 0.05)}
THRESHOLD = 0.5            # canonical: SWITCH iff P(SWITCH) > 0.5
BUDGET = 0.05              # canonical: scene-wise 5 % lowest-margin voxels


def sp_cache_root(ds, seed):
    return OUT / "caches" / "PointNet2_MSG" / ds / f"seed{seed}"


def sp_feat_dir(ds, seed, split):
    return sp_cache_root(ds, seed) / "features" / split


def sp_sem_dir(ds, seed, split):
    return sp_cache_root(ds, seed) / "semantic" / split


def mp_feat_dir(ds, seed, split):
    return OUT11 / "caches" / "PointNet2_MSG" / ds / f"seed{seed}" / "features" / split


def mp_sem_dir(ds, seed, split):
    return OUT11 / "caches" / "PointNet2_MSG" / ds / f"seed{seed}" / "semantic" / split


def geo_dir(ds, split):
    return OUT11 / "geometry" / ds / split


def dirs(protocol, ds, seed, split):
    if protocol == "SP":
        return sp_feat_dir(ds, seed, split), sp_sem_dir(ds, seed, split), geo_dir(ds, split)
    return mp_feat_dir(ds, seed, split), mp_sem_dir(ds, seed, split), geo_dir(ds, split)


def head_checkpoints(ds, seed):
    """Available refinement heads for backbone `seed` -> list of dicts (no new head is trained).

    backbone seed 42: the historical heads E1 / E2 / E3-CPAR / LG-CPAR with head seeds 42, 123, 2027 (fixed-backbone,
                      multiple-head-seed protocol, Stage 05-08).
    backbone seed 123 / 2027: the Stage 11B/11C heads trained on that independently trained backbone (LG-CPAR and its
                      matched neutral-prior control E3-CPAR); E1 and E2 do not exist for these backbones.
    """
    out = []
    if seed == 42:
        for m, (exp, _) in HEADS.items():
            for hs in SEEDS:
                p = historical_head_dir(exp, ds, hs) / "checkpoints/best.pth"
                out.append({"method": m, "experiment": exp, "head_seed": hs, "path": p, "source": "historical",
                            "protocol_family": "fixed_backbone_multi_head_seed"})
    else:
        for m, v in (("LG", "LG"), ("E3_CPAR", "NEUTRAL")):
            p = OUT11 / "cross_backbone" / "PointNet2_MSG" / ds / f"seed{seed}" / v / "checkpoints/best.pth"
            out.append({"method": m, "experiment": "E4_LG_CPAR" if m == "LG" else "E3_CPAR", "head_seed": seed,
                        "path": p, "source": "stage11", "protocol_family": "independent_backbone_and_head"})
    return out


def load_head(entry, device):
    from src.stage11.backbones import torch_load
    ck = torch_load(entry["path"], "cpu")
    if entry["source"] == "historical":
        from src.stage08.models import build_refiner_from_ckpt
        m = build_refiner_from_ckpt(ck, device)
    else:
        from src.stage11.refiner import build_from_ckpt
        m = build_from_ckpt(ck, device)
    info = {"checkpoint": rel(entry["path"]), "checkpoint_sha256": sha256_file(entry["path"]),
            "experiment": ck["experiment"], "head_seed": int(ck["seed"]), "saved_epoch": ck.get("epoch"),
            "parameters": int(sum(q.numel() for q in m.parameters())), "state_sha256": state_hash(m.state_dict())}
    return m, info


# ------------------------------------------------------------------ GPU contention (per-process SM utilisation)
def descendants(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as f:
                    todo += [int(x) for x in f.read().split()]
        except OSError:
            pass
    return set(out)


def pmon_sample():
    """One `nvidia-smi pmon` sample: [{pid, type, sm, mem, fb_mib}] for every GPU process ('-' -> 0)."""
    try:
        p = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "um"], capture_output=True, text=True, timeout=30)
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}
    rows = []
    for line in p.stdout.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        try:
            def num(x):
                return 0.0 if x == "-" else float(x)
            rows.append({"pid": int(f[1]), "type": f[2], "sm": num(f[3]), "mem": num(f[4]), "fb_mib": num(f[9]),
                         "name": f[-1]})
        except (ValueError, IndexError):
            continue
    return {"time": now(), "procs": rows}


def foreign_activity(sample, mine):
    """(max foreign SM %, foreign compute processes, foreign framebuffer MiB) of one pmon sample."""
    if sample.get("error"):
        return None
    fr = [r for r in sample["procs"] if r["pid"] not in mine and r["type"] == "C"]
    return {"max_sm": max([r["sm"] for r in fr], default=0.0), "n_compute": len(fr),
            "fb_mib": float(sum(r["fb_mib"] for r in fr)), "pids": [r["pid"] for r in fr]}


def wait(sec):
    time.sleep(sec)


def rss_mib(pid=None):
    try:
        with open(f"/proc/{pid or 'self'}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0
