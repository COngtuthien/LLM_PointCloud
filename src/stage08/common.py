"""Stage 08 constants, paths, method taxonomy, operating points and small I/O helpers.

Stage 08 is EVALUATION ONLY: no training, no fine-tuning, no BatchNorm update, no threshold search on held-out data,
no API call. Every model runs in eval mode under torch.inference_mode / no_grad; checkpoint files are opened read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np

from src.datasets.dataset_info import DATASETS
from src.utils.common import PROJECT_ROOT, atomic_write_json, now  # noqa: F401

STAGE = "stage08"
DATASETS_ = ["Toronto3D", "ParisLille3D"]
DS_LABEL = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
SEEDS = [42, 123, 2027]

OUT_PW = PROJECT_ROOT / "outputs/previous_work"
OUT_UGL = PROJECT_ROOT / "outputs/ugl_net"
OUT8 = PROJECT_ROOT / "outputs/stage08"
FEAT8 = OUT8 / "feature_cache"
CTX8 = OUT8 / "context_cache"
R8 = PROJECT_ROOT / "results/stage08"
LOG8 = PROJECT_ROOT / "research_logs/stage08"
TAB8 = R8 / "tables"
FIG8 = R8 / "figures"
FIGP8 = OUT8 / "qualitative_private"     # restricted point-geometry renders: server only, never synced/committed
E0_R2_HELDOUT = {ds: PROJECT_ROOT / f"outputs/inference_refinement/PointNet2_MSG/{ds}/multipass_r2/heldout"
                 for ds in DATASETS_}
E0_R2_VAL = {ds: PROJECT_ROOT / f"outputs/inference_refinement/PointNet2_MSG/{ds}/multipass_r2/validation"
             for ds in DATASETS_}

BASELINES = ["PointNet2_MSG", "DGCNN", "RandLANet", "KPConv"]
REFINERS = ["E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR", "E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG"]
SUPPLEMENTARY = ["E2_CrossFit"]
STATIC = ["E3_CPAR", "E4_Rule", "E4_LG_CPAR"]
DYNAMIC = ["E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG"]
BANK_OF = {"E3_CPAR": "neutral", "E4_Rule": "rule", "E4_LG_CPAR": "llm",
           "E5_Dynamic": "neutral", "E6_Dynamic_Rule": "rule", "E6_Dynamic_LG": "llm"}
LABEL = {"PointNet2_MSG": "PointNet++ MSG", "DGCNN": "DGCNN", "RandLANet": "RandLA-Net", "KPConv": "KPConv",
         "E0": "E0 (PointNet++ R2)", "E0_last": "PointNet++ R2 (last.pth)", "E1": "E1", "E1_gated": "E1 (gated 5 %)",
         "E2": "E2", "E3_CPAR": "E3-CPAR", "E4_Rule": "E4-Rule", "E4_LG_CPAR": "E4-LG-CPAR",
         "E5_Dynamic": "E5-Dynamic", "E6_Dynamic_Rule": "E6-Dynamic-Rule", "E6_Dynamic_LG": "E6-Dynamic-LG",
         "E2_CrossFit": "E2-CrossFit (suppl.)"}
MAIN_ORDER = ["PointNet2_MSG", "DGCNN", "RandLANet", "KPConv", "E0", "E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR",
              "E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG"]

# ------------------------------------------------------------------ operating points (all historical, all frozen)
# rule ">"  : Stage 05 trainer (SWITCH iff P(SWITCH) > 0.5)   rule ">=" : Stage 05B calibrated points
OPS = {
    "P": {"budget": 0.05, "threshold": 0.50, "rule": ">", "role": "primary protocol (Stage 05 E2 operating point)"},
    "S": {"budget": 0.02, "threshold": {"Toronto3D": 0.30, "ParisLille3D": 0.75}, "rule": ">=",
          "role": "historical secondary protocol (Stage 05B calibrated, calibration subset of validation)"},
    "b02": {"budget": 0.02, "threshold": 0.50, "rule": ">", "role": "supplementary historical budget (Stage 05)"},
    "b10": {"budget": 0.10, "threshold": 0.50, "rule": ">", "role": "supplementary historical budget (Stage 05)"},
    "all": {"budget": None, "threshold": 0.50, "rule": ">",
            "role": "no gate (E1 canonical operating mode; ungated diagnostic for the other heads)"},
}
CANONICAL_OP = {"E1": "all"}          # every other refinement method: "P"


def canonical_op(method: str) -> str:
    return CANONICAL_OP.get(method, "P")


def op_params(op: str, ds: str):
    o = OPS[op]
    thr = o["threshold"][ds] if isinstance(o["threshold"], dict) else o["threshold"]
    return o["budget"], float(thr), o["rule"]


def class_names(ds):
    return DATASETS[ds]["class_names"]


# ------------------------------------------------------------------ hashing / io
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def state_hash(state_dict) -> str:
    """Hash of every parameter and buffer (sorted keys, fp32 bytes) - identical to src.ugl_net.common.state_hash."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        v = state_dict[k]
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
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


# ------------------------------------------------------------------ offline guard
class NetworkBlocked(RuntimeError):
    pass


_ORIG_CONNECT = socket.socket.connect


def block_network():
    """Stage 08 must run fully offline: any non-local socket connection raises (inherited by DataLoader workers)."""
    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and (host.startswith("127.") or host in ("localhost", "::1") or host.startswith("/")):
            return _ORIG_CONNECT(self, address)
        if self.family == socket.AF_UNIX:
            return _ORIG_CONNECT(self, address)
        raise NetworkBlocked(f"Stage 08 is offline-only; blocked connection to {address!r}")
    socket.socket.connect = guarded
    for k in ("OPENAI_API_KEY", "UGL_ALLOW_PAID_API", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(k, None)
    os.environ["UGL_OPENAI_KEY_FILE"] = "/nonexistent"
    return True


def timer():
    t0 = time.perf_counter()
    return lambda: time.perf_counter() - t0


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
