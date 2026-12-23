"""Stage 05 constants, paths and small helpers shared by every UGL-Net module."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from src.datasets.dataset_info import DATASETS
from src.utils.common import PROJECT_ROOT, atomic_write_json, now  # noqa: F401

STAGE = "stage05"
DATASETS_ = ["Toronto3D", "ParisLille3D"]
EXPERIMENTS = ["E1", "E2"]
SEEDS = [42, 123, 2027]
SPLITS = ["train", "validation"]  # held-out scenes are NEVER touched in Stage 05
BACKBONE = "PointNet2_MSG"

OUT = PROJECT_ROOT / "outputs/ugl_net"
FEATURE_CACHE = OUT / "feature_cache"
CONTEXT_CACHE = OUT / "context_cache"
NORM_DIR = OUT / "normalization"
E0_DIR = OUT / "E0_reference"
SMOKE_DIR = OUT / "smoke"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage05"
RESULTS = PROJECT_ROOT / "results/ugl_net_stage05"
CFG_DIR = PROJECT_ROOT / "configs/ugl_net"

BACKBONE_CKPT = {ds: PROJECT_ROOT / f"outputs/previous_work/{ds}/{BACKBONE}/checkpoints/best.pth" for ds in DATASETS_}
BACKBONE_CFG = {ds: PROJECT_ROOT / f"outputs/previous_work/{ds}/{BACKBONE}/config.yaml" for ds in DATASETS_}
E0_R2_DIR = {ds: PROJECT_ROOT / f"outputs/inference_refinement/{BACKBONE}/{ds}/multipass_r2/validation"
             for ds in DATASETS_}

# Run order of the 12-experiment matrix (pairs E1/E2 per dataset and seed).
RUN_ORDER = [(e, ds, s) for s in SEEDS for ds in DATASETS_ for e in EXPERIMENTS]

# Files whose content defines the trained protocol (hash recorded in every run).
PROTOCOL_FILES = ["src/models/pointnet2_msg.py", "src/models/ugl_net.py", "src/ugl_net/context_branch.py",
                  "src/ugl_net/refinement_head.py", "src/ugl_net/losses.py", "src/ugl_net/dataset.py",
                  "src/ugl_net/trainer.py", "src/ugl_net/early_stopping.py", "src/ugl_net/uncertainty_gate.py",
                  "src/ugl_net/evaluation.py", "configs/ugl_net/common.yaml", "configs/ugl_net/E1.yaml",
                  "configs/ugl_net/E2.yaml"]


def class_names(ds):
    return DATASETS[ds]["class_names"]


def scenes(ds):
    return list(DATASETS[ds]["train_pool"])


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def protocol_code_hash() -> str:
    h = hashlib.sha256()
    for f in PROTOCOL_FILES:
        p = PROJECT_ROOT / f
        h.update(f.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else b"<missing>")
    return h.hexdigest()[:16]


def state_hash(state_dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict):
        v = state_dict[k]
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def load_cfg(exp: str, ds: str, seed: int) -> dict:
    """common.yaml deep-updated with <exp>.yaml; dataset/seed filled in."""
    from src.utils.common import deep_update
    c = yaml.safe_load(open(CFG_DIR / "common.yaml"))
    e = yaml.safe_load(open(CFG_DIR / f"{exp}.yaml"))
    cfg = deep_update(c, e)
    cfg["dataset"], cfg["seed"], cfg["experiment"] = ds, int(seed), exp
    return cfg


def run_dir(exp, ds, seed) -> Path:
    return OUT / exp / ds / f"seed{seed}"


def run_name(exp, ds, seed) -> str:
    return f"{exp}_{ds}_seed{seed}"


def load_json(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, jsonable(obj))
