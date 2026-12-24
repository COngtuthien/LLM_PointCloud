"""Smoke test (validation only; writes to outputs/stage12/_smoke, never part of official results):
short trainings of every ablated variant, strict reload, and reproduction of the stored Stage 11 validation metrics."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import torch

from src.stage12 import common as K
from src.stage12 import evaluate as E
from src.stage12.model import build_from_ckpt12

dev = torch.device("cuda")
bad = []
ds = sys.argv[1] if len(sys.argv) > 1 else "Toronto3D"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 123
CFG = ("A1", "A2", "A3", "A4", "A6", "A7", "A8", "GA060")
part = sys.argv[3] if len(sys.argv) > 3 else "0/1"
i, n = map(int, part.split("/"))
for c in CFG[i::n]:
    r = subprocess.run([sys.executable, "-m", "src.stage12.train", "--config", c, "--dataset", ds, "--seed", str(seed),
                        "--smoke"], capture_output=True, text=True)
    ck = K.head_dir12(c, ds, seed, True) / "checkpoints/best.pth"
    ok = r.returncode == 0 and ck.exists()
    man = K.load_json(K.head_dir12(c, ds, seed, True) / "stage12_manifest.json", {})
    if ok:
        build_from_ckpt12(torch.load(ck, map_location="cpu", weights_only=False), dev)  # own checkpoint
    print("PASS" if ok else "FAIL", "smoke train", c, man.get("trainable_parameters"), man.get("context_input_columns"),
          man.get("bank_kind"), "" if ok else r.stdout[-1500:] + r.stderr[-1500:], flush=True)
    bad += [] if ok else [c]
if i != 0:
    sys.exit(1 if bad else 0)
E.SPLITS = ("validation",)
E.eval_dir = lambda d, s: K.OUT / "_smoke/eval" / d / f"seed{s}"
E.group_heads = lambda g, d, s: ["A0", "A1hist"]
import shutil
shutil.rmtree(K.OUT / "_smoke/eval", ignore_errors=True)
torch.cuda.reset_peak_memory_stats()
E.run_eval(ds, seed, "X", dev)
print("peak GiB", torch.cuda.max_memory_allocated() / 2 ** 30)
hist = K.load_json(K.OUT11 / f"eval/heads/{ds}/HEVAL__{K.ARCH}__seed{seed}.json")["splits"]["validation"]
for c, v in (("A0", "LG"), ("A1hist", "NEUTRAL")):
    n = K.load_json(E.eval_json(c, ds, seed))["splits"]["validation"]
    for op, ho in (("P", "P"), ("all", "all")) + ((("b100", "b10"),) if c == "A0" else ()):
        h = hist["heads"][v]["ops"][ho]
        d = max(abs(n[op]["metrics"][k] - h[k]) for k in ("mIoU", "OA", "mAcc", "macro_F1"))
        ok = d < 1e-9 and n[op]["raw"]["net"] == h["refinement"]["net_corrected_raw"]
        print("PASS" if ok else "FAIL", "reproduce", c, op, f"max|d|={d:.2e}", flush=True)
        bad += [] if ok else [c + op]
sys.exit(1 if bad else 0)
