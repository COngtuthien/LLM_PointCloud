"""Server-side, read-only extraction of lightweight aggregate data for the complete research HTML report.

Run on <SSH_HOST> from the project root, AFTER the Stage 08 controller has finished:
    environments/lidar-pt24/bin/python scripts/extract_report_data_remote.py

Reads (never writes) checkpoints' sibling files, Stage 08 job JSONs and the API ledger; writes ONE file:
    results/stage08/report_data/REMOTE_EXTRACT.json
Contents are aggregate statistics only: training-history curves, run configuration scalars, raw-point confusion
matrices (class x class counts), reference/Oracle summaries and per-entry API costs. No point coordinates, no
sample-level predictions, no prompts, payloads, provider ids or credentials.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage08/report_data/REMOTE_EXTRACT.json"
OPS_KEEP = ("P", "S", "all", "none", "b02", "b10")
HIST_COLS = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_mIoU", "val_OA", "val_mAcc", "val_mIoU_b05",
             "val_OA_b05", "val_mIoU_b02", "val_mIoU_all", "val_OA_all", "train_decision_acc", "is_best",
             "meaningful_improvement", "early_stopping_counter", "optimizer_updates", "best_val_mIoU", "epoch_seconds",
             "train_seconds", "val_seconds", "gpu_peak_mem_gb", "peak_gpu_mem_GB", "max_epochs",
             "train_switch_target_fraction", "grad_norm_mean"]
CFG_KEY = re.compile(r"(lr|learning|weight_decay|batch|epoch|patience|sched|optim|warmup|min_delta|points|budget|"
                     r"threshold|seed|loss|pos_weight|gamma|momentum|steps|accum|gate|kd|prior|hidden|dim|k_|radius|"
                     r"voxel|grid|clip|dropout|t_max|eta|ratio|weight)", re.I)
SECRET = re.compile(r"(key|token|secret|password|api|host|user|ssh|path|dir|root|file)", re.I)


def load(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def num(x):
    if x is None or x == "":
        return None
    if x in ("True", "False"):
        return x == "True"
    try:
        v = float(x)
        return int(v) if v.is_integer() and abs(v) < 2 ** 53 and "." not in x and "e" not in x.lower() else v
    except ValueError:
        return x


def read_history(p):
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    cols = [c for c in HIST_COLS if c in rows[0]]
    return {"columns": cols, "rows": [[num(r.get(c)) for c in cols] for r in rows]}


def flat_cfg(o, prefix=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(flat_cfg(v, f"{prefix}{k}."))
    elif isinstance(o, (int, float, str, bool)) or o is None:
        k = prefix[:-1]
        leaf = k.split(".")[-1]
        if CFG_KEY.search(leaf) and not SECRET.search(leaf) and not (isinstance(o, str) and ("/" in o or len(o) > 60)):
            out[k] = o
    elif isinstance(o, list) and len(o) <= 12 and all(isinstance(x, (int, float, str)) for x in o):
        k = prefix[:-1]
        if CFG_KEY.search(k.split(".")[-1]) and not SECRET.search(k.split(".")[-1]):
            out[k] = o
    return out


def read_cfg(rd):
    for name in ("config.yaml", "config_resolved.yaml", "config.json"):
        p = rd / name
        if p.exists():
            try:
                if p.suffix == ".json":
                    return flat_cfg(load(p, {}))
                import yaml
                return flat_cfg(yaml.safe_load(p.read_text(encoding="utf-8")))
            except Exception as e:  # noqa: BLE001
                return {"_error": str(e)[:120]}
    return {}


def clean(o):
    """NaN/inf -> None so the JSON stays strict (missing values are reported as N/A, never as 0)."""
    if isinstance(o, float):
        return o if o == o and abs(o) != float("inf") else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def main():
    t0 = time.time()
    inv = load(ROOT / "results/stage08/STAGE08_CHECKPOINT_INVENTORY.json")
    runs = {}
    for r in inv["checkpoints"]:
        if not r.get("eligible") or r.get("kind") == "other":
            continue
        rd = (ROOT / r["path"]).parent
        if rd.name == "checkpoints":
            rd = rd.parent
        key = f"{r['dataset']}|{r['method']}|{r['seed']}"
        if key in runs:
            continue
        st = load(rd / "status.json", {}) or {}
        mt = load(rd / "metrics.json", {}) or {}
        runs[key] = {"dataset": r["dataset"], "method": r["method"], "seed": r["seed"], "kind": r["kind"],
                     "history": read_history(rd / "training_history.csv"), "config": read_cfg(rd),
                     "status": {k: v for k, v in st.items() if isinstance(v, (int, float, str, bool)) and not SECRET.search(k)},
                     "metrics_scalars": {k: v for k, v in (mt.items() if isinstance(mt, dict) else [])
                                         if isinstance(v, (int, float, str, bool)) and not SECRET.search(k)}}
    # confusion matrices and per-job timing
    cms, timing = {}, {}
    for ds in ("Toronto3D", "ParisLille3D"):
        for f in sorted(glob.glob(str(ROOT / f"outputs/stage08/{ds}/metrics/*.json"))):
            j = load(f, {})
            jid = j.get("job_id")
            if not jid or jid.startswith("REFS"):
                continue
            e = {}
            for sp, sd in (j.get("splits") or {}).items():
                for op, met in (sd.get("settings") or {}).items():
                    if op in OPS_KEEP and met.get("confusion_matrix") is not None:
                        e.setdefault(sp, {})[op] = [[int(round(x)) for x in row] for row in met["confusion_matrix"]]
                timing.setdefault(jid, {})[sp] = {k: sd.get(k) for k in ("head_seconds", "metric_seconds", "voxels",
                                                                          "forward_seconds", "inference_seconds",
                                                                          "backbone_seconds", "context_seconds")
                                                  if sd.get(k) is not None}
            for k in ("seconds", "wall_seconds", "elapsed_s", "n_parameters", "saved_epoch", "experiment", "seed",
                      "architecture", "aliases", "methods", "representative"):
                if k in j:
                    timing.setdefault(jid, {})[f"_{k}"] = j[k]
            cms[jid] = e
    refs = {}
    for ds in ("Toronto3D", "ParisLille3D"):
        j = load(ROOT / f"outputs/stage08/{ds}/metrics/REFS__{ds}.json", {})
        refs[ds] = j.get("splits")
        refs[ds + "__note"] = j.get("oracle_note")
    # API ledger: per-entry reconciled costs (no ids, payloads or prompts)
    led, entries = [], {}
    p = ROOT / "outputs/ugl_net/llm_teacher_openai/budget/ledger.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            d = entries.setdefault(e["entry_id"], {"entry_id": e["entry_id"]})
            if e["event"] == "reserve":
                d.update(kind=e.get("kind"), model=e.get("model"), mode=e.get("mode"), n_requests=e.get("n_requests"),
                         reserved_usd=e.get("reserved_usd"), prompt_version=e.get("prompt_version"), t_reserve=e.get("t"))
            elif e["event"] == "submitted":
                d["t_submitted"] = e.get("t")
            else:
                d.update(event=e["event"], actual_usd=e.get("actual_usd"), input_tokens=e.get("input_tokens"),
                         output_tokens=e.get("output_tokens"), reasoning_tokens=e.get("reasoning_tokens"), t_final=e.get("t"))
        led = list(entries.values())
    splits = {}
    for ds in ("Toronto3D", "ParisLille3D"):
        sm = load(ROOT / f"datasets/processed/{ds}/split_manifest.json", {}) or {}
        splits[ds] = {k: v for k, v in sm.items() if not isinstance(v, (list, dict)) or k in
                      ("train_pool", "heldout", "scenes", "validation", "class_names", "ignored_labels", "classes")}
    # frozen Knowledge Banks: numeric ratings / priors only (no generated text, no rationales)
    banks = {}
    for kind in ("neutral", "rule", "llm"):
        for ds in ("Toronto3D", "ParisLille3D"):
            b = load(ROOT / f"outputs/ugl_net/cpar_knowledge/{kind}/{ds}_bank.json")
            if not b:
                continue
            banks[f"{kind}|{ds}"] = {
                "classes": b.get("classes"), "group_ids": b.get("group_ids"), "content_sha256": b.get("content_sha256"),
                "n_pairs": b.get("n_pairs"), "n_fallback": b.get("n_fallback"), "transform": b.get("transform"),
                "entries": {k: {"prior": v.get("prior"), "ratings": v.get("ratings"), "fallback": v.get("fallback")}
                            for k, v in (b.get("entries") or {}).items()}}
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": runs, "banks": banks, "confusion": cms, "timing": timing,
           "refs": refs, "ledger_entries": led, "ledger_sha256": __import__("hashlib").sha256(p.read_bytes()).hexdigest()
           if p.exists() else None, "split_manifests": splits, "seconds": time.time() - t0}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(out), separators=(",", ":"), allow_nan=False, default=str), encoding="utf-8")
    os.replace(tmp, OUT)
    print(f"wrote {OUT} {OUT.stat().st_size / 1e6:.2f} MB; runs {len(runs)}, jobs {len(cms)}, ledger {len(led)}, "
          f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
