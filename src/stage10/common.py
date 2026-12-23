"""Stage 10 constants and paths: EVALUATION AND REPORTING ONLY for the Stage 09 baselines (PTv3, LitePT-S).

No training, fine-tuning, optimizer step, BatchNorm statistic update, threshold search, test-time adaptation or API
call happens anywhere in Stage 10. Checkpoints are opened read-only. Metric definitions, raw-point mapping and the
coverage-inference procedure are the Stage 08 "BASE" procedure used for PointNet++ MSG, DGCNN, RandLA-Net and KPConv.
"""
from __future__ import annotations

from src.stage08.common import (DS_LABEL, PROJECT_ROOT, class_names, jsonable, load_json, now, rel,  # noqa: F401
                                save_json, sha256_file, state_hash, timer)

STAGE = "stage10"
OUT9 = PROJECT_ROOT / "outputs/stage09"
OUT10 = PROJECT_ROOT / "outputs/stage10"
R9 = PROJECT_ROOT / "results/stage09"
R10 = PROJECT_ROOT / "results/stage10"
LOG10 = PROJECT_ROOT / "research_logs/stage10"
R8 = PROJECT_ROOT / "results/stage08"
OUT8 = PROJECT_ROOT / "outputs/stage08"

# (run id, run name, model registry name, dataset) - the four official Stage 09 runs
RUNS = [("01", "ptv3_toronto_seed42", "PTv3", "Toronto3D"),
        ("02", "ptv3_paris_seed42", "PTv3", "ParisLille3D"),
        ("03", "litept_toronto_seed42", "LitePT", "Toronto3D"),
        ("04", "litept_paris_seed42", "LitePT", "ParisLille3D")]
RUN_BY_NAME = {r[1]: r for r in RUNS}
SEED = 42
EVAL_TORCH_SEED = 42          # torch RNG re-seeded before every split pass (serialization-order shuffle)
SPLITS = ("validation", "heldout")   # validation FIRST: reproduction check gates the held-out pass
MODEL_LABEL = {"PTv3": "Point Transformer V3", "LitePT": "LitePT"}
MODEL_YEAR = {"PTv3": 2024, "LitePT": 2026}
MODEL_VENUE = {"PTv3": "CVPR 2024", "LitePT": "CVPR 2026"}
ALIAS_PRIORITY = ["best.pth", "epoch_050.pth", "epoch_100.pth", "epoch_150.pth", "epoch_200.pth", "final.pth",
                  "last.pth"]
REPRO_TOL_FULL = 0.005        # |validation mIoU (this stage) - Stage 09 final validation mIoU| tolerance
REPRO_HARD_STOP = 0.02        # beyond this the reconstruction is considered broken: no held-out pass


def job_file(ds, job_id):
    return OUT10 / ds / "metrics" / (job_id.replace("|", "__") + ".json")


def pred_file(ds, job_id, split):
    d = OUT10 / ds / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    return d / (job_id.replace("|", "__") + f"_{split}.npz")


def tiles_file(ds, job_id):
    return job_file(ds, job_id).with_name(job_file(ds, job_id).stem + "_tiles_heldout.npz")
