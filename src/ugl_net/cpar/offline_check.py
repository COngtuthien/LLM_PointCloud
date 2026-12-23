"""S17 — offline inference check: a trained LG-CPAR (or Rule if LG is blocked) model runs inference without the
OpenAI SDK, without credentials and with every outbound socket connection refused (guard installed BEFORE imports).
Run by the controller with UGL_OPENAI_KEY_FILE=/nonexistent, OPENAI_API_KEY unset and an invalid proxy.
"""
from __future__ import annotations

import os
import socket
import sys

ATTEMPTS = []
_orig = socket.socket.connect


def _guard(self, addr):
    ATTEMPTS.append(str(addr))
    raise OSError("network disabled by offline check")


socket.socket.connect = _guard

import torch  # noqa: E402

from src.ugl_net.common import save_json, run_dir  # noqa: E402
from src.ugl_net.cpar.analysis import load_model  # noqa: E402
from src.ugl_net.dataset import CachedSplit  # noqa: E402
from src.ugl_net.evaluation import predict_switch_prob  # noqa: E402
from src.utils.common import PROJECT_ROOT, now  # noqa: E402


def main():
    exp = "E4_LG_CPAR" if (run_dir("E4_LG_CPAR", "Toronto3D", 42) / "checkpoints/best.pth").exists() else "E4_Rule"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"experiment": exp, "time": now(), "device": dev}
    for ds in ("Toronto3D", "ParisLille3D"):
        m, _ = load_model(exp, ds, 42, dev)
        va = CachedSplit(ds, "validation", torch.device(dev), pool="all", max_rows=20000)
        p, t = predict_switch_prob(m, va, amp=True)
        res[ds] = {"voxels": int(va.n), "finite": bool(torch.isfinite(p).all()), "seconds": t,
                   "prior_buffer_in_checkpoint": "pair_prior" in m.state_dict()}
    res["openai_imported"] = "openai" in sys.modules
    res["api_key_env_present"] = "OPENAI_API_KEY" in os.environ
    res["key_file_env"] = os.environ.get("UGL_OPENAI_KEY_FILE")
    res["network_connect_attempts"] = ATTEMPTS
    res["passed"] = (not res["openai_imported"] and not res["api_key_env_present"] and not ATTEMPTS
                     and all(res[ds]["finite"] for ds in ("Toronto3D", "ParisLille3D")))
    save_json(PROJECT_ROOT / "research_logs/ugl_net_stage07_revised/OFFLINE_INFERENCE_CHECK.json", res)
    print(res)
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
