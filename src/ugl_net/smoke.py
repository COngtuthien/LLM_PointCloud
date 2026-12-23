"""GPU smoke tests for E1 and E2 on both datasets (seed 42, smoke overrides: 5 steps/epoch, 2 epochs, 50k training
voxels per scene, FULL validation split).

Per (experiment, dataset):
  1. trainer subprocess with --stop-after-epoch 1  -> forward, backward, optimizer update, checkpoint save,
     validation inference, status INTERRUPTED_RESUMABLE;
  2. trainer subprocess again                       -> resume from last.pth, epoch 2, final evaluation, COMPLETED;
  3. in-process checks: history epochs [1, 2], optimizer updates = 2 x steps, best.pth reload reproduces the saved
     validation switch probabilities, initial state identical for E1/E2 of the same dataset and seed,
     backbone checkpoint hash unchanged, a third launch reports ALREADY_COMPLETE (duplicate prevention).
Writes outputs/ugl_net/smoke/smoke_report.json.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from src.ugl_net.common import DATASETS_, PROJECT_ROOT, SMOKE_DIR, load_json, protocol_code_hash, save_json
from src.ugl_net.structural_branch import checkpoint_sha256
from src.utils.common import now

SEED = 42


def _trainer(exp, ds, rd, extra=()):
    t = time.time()
    p = subprocess.run([sys.executable, "-m", "src.ugl_net.trainer", "--exp", exp, "--dataset", ds, "--seed", str(SEED),
                        "--smoke", "--out", str(rd), *extra], cwd=PROJECT_ROOT, capture_output=True, text=True)
    (rd.parent / f"{rd.name}_stdout.log").open("a").write(p.stdout + p.stderr)
    return p.returncode, p.stdout, time.time() - t


def check_one(exp, ds):
    rd = SMOKE_DIR / f"{exp}_{ds}"
    if rd.exists():
        shutil.rmtree(rd)
    r = {"experiment": exp, "dataset": ds, "checks": {}}
    h0 = checkpoint_sha256(ds)
    rc1, out1, t1 = _trainer(exp, ds, rd, ("--stop-after-epoch", "1"))
    st1 = load_json(rd / "status.json", {})
    r["checks"]["epoch1_interrupted_resumable"] = rc1 == 3 and st1.get("status") == "INTERRUPTED_RESUMABLE"
    r["checks"]["checkpoints_saved"] = all((rd / "checkpoints" / f).exists() for f in ("initial.pth", "best.pth", "last.pth"))
    rc2, out2, t2 = _trainer(exp, ds, rd)
    st2 = load_json(rd / "status.json", {})
    r["checks"]["resumed_and_completed"] = rc2 == 0 and st2.get("status") == "COMPLETED"
    r["checks"]["resume_logged"] = "resumed from last.pth at epoch 1" in (rd / "training.log").read_text()
    hist = (rd / "training_history.csv").read_text().strip().splitlines()
    import csv
    rows = list(csv.DictReader(hist))
    steps = 5
    r["checks"]["history_epochs_1_2"] = [int(x["epoch"]) for x in rows] == [1, 2]
    r["checks"]["optimizer_updates"] = int(rows[-1]["optimizer_updates"]) == 2 * steps if rows else False
    r["checks"]["finite_losses"] = all(np.isfinite(float(x["train_loss"])) for x in rows)
    # reload best checkpoint and reproduce the saved validation probabilities
    from src.models.ugl_net import build_refiner
    from src.ugl_net.dataset import CachedSplit
    from src.ugl_net.evaluation import predict_switch_prob
    dev = torch.device("cuda")
    ck = torch.load(rd / "checkpoints/best.pth", map_location=dev, weights_only=False)  # own checkpoint
    va = CachedSplit(ds, "validation", dev, pool="all")
    m = build_refiner(va.C, ck["ctx_dim"], ck["config"]["model"]).to(dev)
    m.load_state_dict(ck["model"])
    prob, _ = predict_switch_prob(m, va)
    saved = np.concatenate([np.load(rd / "predictions/validation" / f"{s}_switch_prob.npy") for s in va.scenes])
    r["checks"]["reload_reproduces_predictions"] = bool(np.abs(prob.cpu().numpy().astype(np.float16).astype(np.float32)
                                                                - saved.astype(np.float32)).max() < 2e-3)
    met = load_json(rd / "metrics.json", {})
    r["checks"]["validation_metrics_written"] = bool(met.get("primary", {}).get("mIoU"))
    r["checks"]["evaluation_files"] = all((rd / "evaluation" / f).exists() for f in (
        "confusion_matrix.csv", "per_class_metrics.csv", "refinement_metrics.json", "uncertainty_metrics.json",
        "efficiency_metrics.json"))
    r["checks"]["backbone_unchanged"] = checkpoint_sha256(ds) == h0
    rc3, out3, _ = _trainer(exp, ds, rd)
    r["checks"]["duplicate_run_skipped"] = rc3 == 0 and "ALREADY_COMPLETE" in out3
    init = load_json(rd / "initialization_manifest.json", {})
    r["initial_state_sha256"] = init.get("initial_state_sha256")
    r["trainable_parameters"] = init.get("trainable_parameters")
    r["E0_mIoU"] = met.get("E0", {}).get("mIoU")
    r["smoke_primary_mIoU"] = met.get("primary", {}).get("mIoU")
    r["seconds"] = {"phase1": t1, "phase2": t2}
    r["peak_gpu_memory_GB"] = st2.get("gpu_peak_mem_GB")
    r["passed"] = all(r["checks"].values())
    if not r["passed"]:
        r["stdout_tail"] = (out1 + out2)[-3000:]
    del va, m
    torch.cuda.empty_cache()
    return r


def main():
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    res = []
    for ds in DATASETS_:
        for exp in ("E1", "E2"):
            r = check_one(exp, ds)
            res.append(r)
            print(f"[smoke] {exp} {ds}: {'PASSED' if r['passed'] else 'FAILED'} {r['checks']}", flush=True)
    same_init = {ds: len({r["initial_state_sha256"] for r in res if r["dataset"] == ds}) == 1 for ds in DATASETS_}
    rep = {"passed": all(r["passed"] for r in res) and all(same_init.values()), "runs": res,
           "identical_E1_E2_initial_state": same_init, "protocol_code_hash": protocol_code_hash(),
           "note": "smoke runs use 5 steps/epoch and 50k training voxels per scene; their metrics are NOT results",
           "created": now()}
    save_json(SMOKE_DIR / "smoke_report.json", rep)
    print("SMOKE", "PASSED" if rep["passed"] else "FAILED", flush=True)
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
