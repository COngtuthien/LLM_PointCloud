"""Shared utilities: paths, atomic I/O, seeding, HDD safety checks, environment info."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

# Project root: $PROJECT_ROOT if set, otherwise the repository checkout that contains this file.
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
# Optional storage guard (see scripts/env_vars.example.sh). When LIDAR_STORAGE_MOUNT is set, every writer refuses to
# run unless that path is a mount point (with filesystem UUID LIDAR_STORAGE_UUID, if set) and the project root lies on
# it. Unset = no check.
HDD_MOUNT = os.environ.get("LIDAR_STORAGE_MOUNT", "")
HDD_UUID = os.environ.get("LIDAR_STORAGE_UUID", "")


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_text(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def hdd_ok() -> tuple[bool, str]:
    """True only if the configured project storage is mounted (no check when LIDAR_STORAGE_MOUNT is unset).

    Prevents silently writing to a (nearly full) system disk when an external data disk is disconnected
    and its mount point is just an empty directory on '/'.
    """
    if not HDD_MOUNT:
        return True, "storage guard disabled (LIDAR_STORAGE_MOUNT unset)"
    if not os.path.ismount(HDD_MOUNT):
        return False, f"{HDD_MOUNT} is not a mount point"
    try:
        uuid = subprocess.run(["findmnt", "-no", "UUID", HDD_MOUNT], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception as e:  # pragma: no cover
        return False, f"findmnt failed: {e}"
    if HDD_UUID and uuid != HDD_UUID:
        return False, f"unexpected filesystem UUID at {HDD_MOUNT}: {uuid!r}"
    real = os.path.realpath(PROJECT_ROOT)
    if not real.startswith(HDD_MOUNT + "/"):
        return False, f"project root resolves outside HDD: {real}"
    return True, "ok"


def free_gb(path=None) -> float:
    st = os.statvfs(str(path or PROJECT_ROOT))
    return st.f_bavail * st.f_frsize / 1e9


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def environment_info() -> dict:
    info = {"python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "time": now()}
    try:
        import torch
        info.update(torch=torch.__version__, cuda_runtime=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    except ImportError:
        pass
    for mod in ("scipy", "pandas", "sklearn", "plyfile", "yaml"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        info["nvidia_driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        pass
    return info


def load_yaml(path) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_override(s: str):
    """'train.lr=0.01' -> (['train','lr'], 0.01) using YAML scalar parsing."""
    import yaml
    key, val = s.split("=", 1)
    return key.split("."), yaml.safe_load(val)


def apply_overrides(cfg: dict, overrides) -> dict:
    for o in overrides or []:
        keys, val = parse_override(o)
        d = cfg
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = val
    return cfg
