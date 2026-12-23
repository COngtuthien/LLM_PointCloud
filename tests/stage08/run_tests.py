"""Stage 08 test runner (same conventions as tests/ugl_net/run_tests.py; pytest not installed on the server).

python -m tests.stage08.run_tests [--only test_metrics ...] [--report path.json]
"""
from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import sys
import time
import traceback
from pathlib import Path

from tests.ugl_net._util import Skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    mods = sorted(m.name for m in pkgutil.iter_modules([str(Path(__file__).parent)]) if m.name.startswith("test_"))
    if a.only:
        mods = [m for m in mods if m in a.only]
    res = []
    for mn in mods:
        mod = importlib.import_module(f"tests.stage08.{mn}")
        for fn in sorted(n for n in dir(mod) if n.startswith("test_")):
            t0 = time.time()
            try:
                getattr(mod, fn)()
                st, msg = "PASSED", ""
            except Skip as e:
                st, msg = "SKIPPED", str(e)
            except Exception:  # noqa: BLE001
                st, msg = "FAILED", traceback.format_exc()[-3000:]
            res.append({"module": mn, "test": fn, "status": st, "seconds": round(time.time() - t0, 2), "message": msg})
            print(f"{st:8s} {mn}::{fn} ({time.time() - t0:.1f}s) {msg.splitlines()[-1] if msg else ''}", flush=True)
    summ = {k: sum(r["status"] == k for r in res) for k in ("PASSED", "FAILED", "SKIPPED")}
    print(json.dumps(summ))
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps({"summary": summ, "results": res,
                                              "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    sys.exit(1 if summ["FAILED"] else 0)


if __name__ == "__main__":
    main()
