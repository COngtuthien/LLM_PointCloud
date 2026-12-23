"""Stage 11 constants, paths, experiment matrix and small helpers.

Independent namespace: every new artifact goes to outputs/stage11, results/stage11 and research_logs/stage11. Historical
Stage 00-10 artifacts are read-only inputs (their hashes are recorded by the audit and re-checked by the verifier).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from src.datasets.dataset_info import DATASETS
from src.utils.common import PROJECT_ROOT, atomic_write_json, now  # noqa: F401

STAGE = "stage11"
DATASETS_ = ["Toronto3D", "ParisLille3D"]
DS_LABEL = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
SEEDS = [42, 123, 2027]
NEW_SEEDS = [123, 2027]

CLASSIC = ["PointNet2_MSG", "DGCNN", "RandLANet", "KPConv"]
MODERN = ["PTv3", "LitePT"]
ARCHS = CLASSIC + MODERN
ARCH_LABEL = {"PointNet2_MSG": "PointNet++ MSG", "DGCNN": "DGCNN", "RandLANet": "RandLA-Net", "KPConv": "KPConv",
              "PTv3": "PTv3", "LitePT": "LitePT"}
S09_RUN = {("PTv3", "Toronto3D"): "ptv3_toronto", ("PTv3", "ParisLille3D"): "ptv3_paris",
           ("LitePT", "Toronto3D"): "litept_toronto", ("LitePT", "ParisLille3D"): "litept_paris"}

OUT11 = PROJECT_ROOT / "outputs/stage11"
R11 = PROJECT_ROOT / "results/stage11"
LOG11 = PROJECT_ROOT / "research_logs/stage11"
OUT_PW = PROJECT_ROOT / "outputs/previous_work"
OUT9 = PROJECT_ROOT / "outputs/stage09"
OUT_UGL = PROJECT_ROOT / "outputs/ugl_net"
KNOW = OUT_UGL / "cpar_knowledge"

ENV_CLASSIC = PROJECT_ROOT / "environments/lidar-pt24/bin/python"      # historical env of the four baselines
ENV_S09 = PROJECT_ROOT / "environments/stage09-ptv3/bin/python"        # lidar-pt24 + spconv (PTv3 / LitePT)

# LG-CPAR variants trained in Stage 11C (existing configs, unchanged): primary + matched neutral-prior control
VARIANTS = {"LG": "E4_LG_CPAR", "NEUTRAL": "E3_CPAR"}

# Native feature tap of every backbone (verified in tests/stage11 and recorded in T11C_01)
FEATURE_TAP = {
    "PointNet2_MSG": {"layer": "fp1 output (input of the segmentation head)", "dim": 128},
    "DGCNN": {"layer": "conv8 output (256-D, before dropout + conv9 classifier)", "dim": 256},
    "RandLANet": {"layer": "head[1] output (32-D 'feat32', before dropout + classifier)", "dim": 32},
    "KPConv": {"layer": "head[0] output (128-D Unary, before the head_softmax Unary)", "dim": 128},
    "PTv3": {"layer": "backbone point.feat (64-D decoder output, input of seg_head)", "dim": 64},
    "LitePT": {"layer": "backbone point.feat (72-D decoder output, input of seg_head)", "dim": 72},
}
STRUCT_DIM = 128   # verified: configs/ugl_net/common.yaml model.struct_dim

# Frozen LG-CPAR operating point (configs/ugl_net/E4_LG_CPAR.yaml + common.yaml + Stage 08 OPS["P"])
CANONICAL = {"train_budget": 0.10, "eval_budget": 0.05, "learned_coef": 0.35, "prior_coef": 0.30, "threshold": 0.5,
             "threshold_rule": ">"}

# Stage 11D corruption design (fixed before any corrupted evaluation)
CORRUPTION_SEEDS = [42, 123, 2027]
CORRUPTIONS = {
    "noise": {"param": "sigma_m", "levels": [0.01, 0.03, 0.05]},
    "dropout": {"param": "drop_fraction", "levels": [0.10, 0.30, 0.50]},
    "density": {"param": "reduction_fraction", "levels": [0.25, 0.50, 0.75]},
    "occlusion": {"param": "occluded_fraction_target", "levels": [0.10, 0.20, 0.30]},
}
DENSITY_CELL_M = 10.0
OCCLUSION_RADIUS_M = 5.0


def class_names(ds):
    return DATASETS[ds]["class_names"]


def combo_name(arch, ds, seed):
    return f"{arch}__{ds}__seed{seed}"


def baseline_dir(arch, ds, seed) -> Path:
    """Run directory of a backbone training run (seed 42 = historical, read-only)."""
    if seed == 42:
        return OUT_PW / ds / arch if arch in CLASSIC else OUT9 / f"{S09_RUN[(arch, ds)]}_seed42"
    return OUT11 / "baselines" / arch / ds / f"seed{seed}"


def baseline_ckpt(arch, ds, seed) -> Path:
    return baseline_dir(arch, ds, seed) / "checkpoints/best.pth"


def cache_root(arch, ds, seed) -> Path:
    return OUT11 / "caches" / arch / ds / f"seed{seed}"


def head_dir(arch, ds, seed, variant) -> Path:
    return OUT11 / "cross_backbone" / arch / ds / f"seed{seed}" / variant


def historical_head_dir(exp, ds, seed) -> Path:
    return OUT_UGL / exp / ds / f"seed{seed}"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def state_hash(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, jsonable(obj))


def load_json(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def rel(p) -> str:
    try:
        return str(Path(p).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def timer():
    t0 = time.perf_counter()
    return lambda: time.perf_counter() - t0


def gpu_snapshot() -> dict:
    """GPU utilisation / memory and the compute processes visible to this account (for contention records)."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,"
                            "clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        u, mu, mt, temp, clk = [x.strip() for x in q.stdout.strip().split(",")]
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        apps = []
        for line in a.stdout.strip().splitlines():
            if line.strip():
                pid, mem = [x.strip() for x in line.split(",")]
                apps.append({"pid": int(pid), "used_mib": float(mem)})
        mine = os.getpid()
        foreign = [x for x in apps if x["pid"] != mine]
        return {"time": now(), "util_percent": float(u), "mem_used_mib": float(mu), "mem_total_mib": float(mt),
                "temperature_c": float(temp), "sm_clock_mhz": float(clk), "compute_apps": apps,
                "foreign_compute_apps": len(foreign), "foreign_mem_mib": float(sum(x["used_mib"] for x in foreign))}
    except Exception as e:  # pragma: no cover
        return {"time": now(), "error": str(e)}
