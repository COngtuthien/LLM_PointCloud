"""Freeze the Stage 12 protocol before any official run: configurations, grids, decision rules, job manifest, code hashes.
Writes outputs/stage12/{PROTOCOL.json,PROTOCOL.sha256}, results/stage12/manifests/JOB_MANIFEST.json, EXPERIMENT_PLAN.md.
Refuses to overwrite an existing frozen protocol. Usage: python -m src.stage12.freeze"""
from __future__ import annotations

import hashlib
import json
import sys

from src.stage12.common import (ALPHA_GRID, ARCH, BETA, BETA_GRID, CONFIGS, DATASETS_, DS_LABEL, GAMMA_GRID, OUT, PROJECT_ROOT,
                                RES, SEEDS, SHUFFLE_SEED, THRESHOLD, head_dir12, needs_training, now, rel, save_json,
                                sha256_file)
from src.stage12.jobs import build_jobs
from src.stage12.tables import md_table

CODE = ["common", "model", "train", "cache", "evaluate", "jobs", "controller"]
RULES = {
    "primary_metric": "raw-point mIoU; paired difference on the same backbone checkpoint and head seed; three seeds",
    "intervals": "95 % t interval over the 3 paired seed differences (df = 2); in addition a spatial cluster bootstrap over 25 m "
                 "tiles (2,000 resamples, same tiles for all seeds) that is conditional on the three trained models",
    "smallest_effect_of_interest_pp": 0.10,
    "SUPPORTED": "mean paired difference > 0, all three seeds > 0, and the t interval excludes 0",
    "UNSUPPORTED": "mean paired difference <= 0, or the upper t limit is below 0.10 pp",
    "INCONCLUSIVE": "everything else",
    "H1": "context refinement improves the backbone: A3 - E0", "H2": "class-pair modulation adds to context refinement: A1 - A3",
    "H3": "LLM prior adds to the same architecture without it: A0 - A1", "H4": "correct prior beats a shuffled prior: A0 - A8",
    "H5": "gating reduces harmful transitions: A5 - A0 in introduced raw-point errors (percent of evaluated raw points)",
    "H6": "robustness: SUPPORTED if the range of the 3-seed mean mIoU over the alpha grid and over the gamma grid is <= 0.50 pp, "
          "UNSUPPORTED if either range exceeds 1.00 pp, else INCONCLUSIVE (validation; held-out reported)",
    "endpoints": "each dataset is judged separately on held-out; validation is reported next to it (checkpoints were selected there)",
    "multiplicity": "no correction; all comparisons are listed", "selection": "no configuration is selected from these results"}


def describe(j):
    f = j["id"].split("|")
    d = {**j, "protocol": "multipass_r2"}
    if f[0] == "TRAIN":
        c, ds, s = f[1], f[2], int(f[3])
        d.update(dataset=ds, backbone=ARCH, backbone_seed=s, refinement_seed=s, configuration={"id": c, **CONFIGS[c]},
                 output_dir=rel(head_dir12(c, ds, s)), expected_artifacts=["checkpoints/best.pth", "checkpoints/last.pth",
                 "metrics.json", "training_history.csv", "stage12_manifest.json"],
                 validation="status COMPLETED; stop reason EARLY_STOPPED / COMPLETED_AT_100 / COMPLETED_AT_200; strict reload in EVAL")
    elif f[0] in ("CACHE", "EVAL", "DESC"):
        d.update(dataset=f[1], backbone=ARCH, backbone_seed=int(f[2]), output_dir={
            "CACHE": f"outputs/stage12/caches/{ARCH}/{f[1]}/seed{f[2]}"}.get(f[0], f"outputs/stage12/eval/{f[1]}/seed{f[2]}"),
            expected_artifacts=["CACHE_REPORT.json"] if f[0] == "CACHE" else ["one JSON per head"],
            validation="equals the original training cache" if f[0] == "CACHE" else "delta OA equals net / total for every operating point")
    else:
        d.update(output_dir="results/stage12", expected_artifacts=[], validation="exit code 0")
    return d


def units():
    """Logical experiment units (config x dataset x seed) and how each is obtained."""
    U = {"reused": 0, "newly_trained": 0, "inference_only": 0}
    for c in CONFIGS:
        for ds in DATASETS_:
            for s in SEEDS:
                if c == "R0":
                    continue
                U["inference_only" if c == "A5" else "newly_trained" if needs_training(c, ds, s) else "reused"] += 1
    U["inference_only"] += (len(BETA_GRID) - 1) * len(DATASETS_) * len(SEEDS)
    return U


def main():
    p = OUT / "PROTOCOL.json"
    if p.exists():
        print("protocol already frozen:", (OUT / "PROTOCOL.sha256").read_text())
        sys.exit(0)
    jobs = [describe(j) for j in build_jobs()]
    kinds = {}
    for j in jobs:
        kinds[j["id"].split("|")[0]] = kinds.get(j["id"].split("|")[0], 0) + 1
    P = {"stage": "stage12", "frozen": now(), "protocol": "multipass_r2 caches, backbone seed = head seed", "seeds": SEEDS,
         "configs": CONFIGS, "alpha_grid": ALPHA_GRID, "gamma_grid": GAMMA_GRID, "beta_grid": BETA_GRID, "beta": BETA,
         "threshold": THRESHOLD, "shuffle_seed": SHUFFLE_SEED, "decision_rules": RULES, "units": units(), "job_kinds": kinds,
         "code_sha256": {f"src/stage12/{c}.py": sha256_file(PROJECT_ROOT / f"src/stage12/{c}.py") for c in CODE},
         "jobs": jobs}
    save_json(p, P)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "PROTOCOL.sha256").write_text(h)
    save_json(RES / "manifests/JOB_MANIFEST.json", P)
    est = sum(j["est_minutes"] for j in jobs) / 60
    cf = [{"id": c, "description": d["label"], "alpha": d["alpha"], "gamma": d["gamma"], "context": d["context"],
           "prior": d["bank"], "how": d["kind"], "phase": d["phase"]} for c, d in CONFIGS.items()]
    L = ["# Stage 12 - experiment plan", "", f"Frozen {P['frozen']}, sha256 `{h}`. No official Stage 12 result existed at that time.", "",
         "## Design", "", "- Frozen PointNet++ MSG backbones (seeds 42, 123, 2027); head seed = backbone seed; multipass_r2 caches everywhere.",
         "- Selection: validation mIoU at the 5 % gate, threshold 0.5. Held-out is evaluated for every listed configuration and never used for a choice.",
         "- E1 exists only on backbone seed 42 (three head seeds). Comparisons with E1 use that fixed-backbone family and are labelled so.",
         "- R0 repeats A0 on seed 42 to measure retraining noise. It is not part of any result.",
         "- The Shuffled Prior uses one fixed permutation (seed " + str(SHUFFLE_SEED) + ", declared in Stage 07).", "",
         "## Configurations", "", md_table(cf), "", "## Grids", "", f"- alpha {ALPHA_GRID}\n- gamma {GAMMA_GRID}\n- beta {BETA_GRID}", "",
         "## Decision rules (fixed before the runs)", ""] + [f"- **{k}**: {v}" for k, v in RULES.items()] + [
         "", "## Workload", "", f"- Units: {P['units']}", f"- Jobs: {len(jobs)} {kinds}", f"- Estimated time: {est:.1f} h", "",
         "## Jobs", "", md_table([{"job": j["id"], "phase": j["phase"], "VRAM GiB": j["est_vram_GiB"], "min": j["est_minutes"],
                                   "depends on": len(j["deps"])} for j in jobs]), ""]
    (RES / "EXPERIMENT_PLAN.md").write_text("\n".join(L), encoding="utf-8")
    print(h, P["units"], len(jobs), kinds, f"{est:.1f} h")


if __name__ == "__main__":
    main()
