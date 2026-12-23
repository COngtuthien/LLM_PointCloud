"""Stage 11 S00 - audit of Stage 00-10 and protocol freeze (CPU only, read-only on every historical artifact).

Writes results/stage11/audits/AUDIT_STAGE00_10.json (hashes of code, configs, checkpoints, dataset splits, completed
experiment ids, historical metrics, environment), the integrity snapshot results/stage11/audits/INTEGRITY_BEFORE.json
(re-checked by the verifier at the end) and the frozen protocol results/stage11/configs/STAGE11_PROTOCOL.json (+ sha256).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import yaml

from src.stage11.common import (ARCHS, CANONICAL, CORRUPTIONS, DATASETS_, DENSITY_CELL_M, FEATURE_TAP, NEW_SEEDS,
                                OCCLUSION_RADIUS_M, OUT_PW, OUT_UGL, OUT9, PROJECT_ROOT, R11, SEEDS, VARIANTS,
                                baseline_ckpt, gpu_snapshot, load_json, now, rel, save_json, sha256_file)

PROTECTED_GLOBS = [
    "outputs/previous_work/*/*/checkpoints/*.pth", "outputs/previous_work/*/*/status.json",
    "outputs/previous_work/*/*/config.yaml", "outputs/previous_work/*/*/metrics/*.json",
    "outputs/stage09/*_seed42/checkpoints/*.pth", "outputs/stage09/*_seed42/status.json",
    "outputs/stage09/*_seed42/config.yaml",
    "outputs/ugl_net/E1/*/*/checkpoints/*.pth", "outputs/ugl_net/E2/*/*/checkpoints/*.pth",
    "outputs/ugl_net/E3_CPAR/*/*/checkpoints/*.pth", "outputs/ugl_net/E4_Rule/*/*/checkpoints/*.pth",
    "outputs/ugl_net/E4_LG_CPAR/*/*/checkpoints/*.pth", "outputs/ugl_net/*/*/*/metrics.json",
    "outputs/ugl_net/cpar_knowledge/*/*_bank.json", "outputs/ugl_net/cpar_knowledge/manifests/*.json",
    "outputs/ugl_net/normalization/*.npz", "outputs/ugl_net/feature_cache/*/*/manifest.json",
    "outputs/ugl_net/context_cache/*/*/manifest.json", "outputs/stage08/feature_cache/*/*/manifest.json",
    "outputs/stage08/context_cache/*/*/manifest.json", "outputs/stage08/*/metrics/*.json",
    "outputs/stage10/*/metrics/*.json", "results/stage08/*.json", "results/stage08/*.md", "results/stage10/*.md",
    "results/stage10/report_data/*.json", "results/PointCloud_Complete_Research_Report.html",
    "results/stage10/PointCloud_Complete_Research_Report_Stage10.html",
    "datasets/processed/*/*/split.npy", "datasets/processed/*/*/sub_xyz.npy", "datasets/processed/*/*/raw_to_sub.npy",
    "datasets/processed/*/*/raw_labels.npy", "datasets/processed/*/*/sub_labels.npy",
    "configs/default.yaml", "configs/models/*.yaml", "configs/stage09/*.yaml", "configs/ugl_net/*.yaml",
]
FROZEN_CODE = ["src/stage11/common.py", "src/stage11/backbones.py", "src/stage11/context.py", "src/stage11/caches.py",
               "src/stage11/refiner.py", "src/stage11/head_train.py", "src/stage11/evaluate.py",
               "src/stage11/corruption.py", "src/stage11/pipeline.py", "src/stage11/robustness.py",
               "src/stage11/latency.py", "src/stage11/jobs.py", "src/stage11/controller.py"]
HISTORICAL_CODE = ["src/training/trainer.py", "src/training/train.py", "src/datasets/patch_dataset.py",
                   "src/datasets/preprocess.py", "src/datasets/dataset_info.py", "src/models/__init__.py",
                   "src/models/pointnet2_msg.py", "src/models/dgcnn.py", "src/models/randlanet.py", "src/models/kpconv.py",
                   "src/stage09/experiment.py", "src/stage09/train.py", "src/stage09/data.py",
                   "src/stage09/models/__init__.py", "src/stage09/models/ptv3.py", "src/stage09/models/litept.py",
                   "src/ugl_net/trainer.py", "src/ugl_net/dataset.py", "src/ugl_net/feature_cache.py",
                   "src/ugl_net/context_features.py", "src/ugl_net/cpar/model.py", "src/ugl_net/cpar/modulation.py",
                   "src/ugl_net/cpar/trainer.py", "src/ugl_net/cpar/prior_bank.py", "src/ugl_net/cpar/feature_groups.py",
                   "src/models/ugl_net.py", "src/ugl_net/refinement_head.py", "src/ugl_net/context_branch.py",
                   "src/ugl_net/losses.py", "src/ugl_net/uncertainty_gate.py", "src/ugl_net/evaluation.py",
                   "src/inference/multipass.py", "src/stage08/metrics.py", "src/stage08/evaluate.py",
                   "src/analysis/common.py"]


def text_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_hash(files):
    h = hashlib.sha256()
    per = {}
    for f in files:
        p = PROJECT_ROOT / f
        b = p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else b"<missing>"
        h.update(f.encode())
        h.update(b)
        per[f] = hashlib.sha256(b).hexdigest()
    return h.hexdigest(), per


def integrity_snapshot():
    files = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(glob.glob(str(PROJECT_ROOT / g))):
            files[rel(p)] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    return {"created": now(), "n_files": len(files), "files": files}


def verify_canonical():
    c = yaml.safe_load(open(PROJECT_ROOT / "configs/ugl_net/common.yaml"))
    lg = yaml.safe_load(open(PROJECT_ROOT / "configs/ugl_net/E4_LG_CPAR.yaml"))
    found = {"train_budget": float(lg["train_pool"]), "eval_budget": float(lg["primary_eval"]),
             "learned_coef": float(lg["cpar"]["learned_coef"]), "prior_coef": float(lg["cpar"]["prior_coef"]),
             "threshold": float(c["decision_threshold"]), "threshold_rule": ">",
             "struct_dim": int(c["model"]["struct_dim"]), "epochs": int(lg["training"]["absolute_max_epochs"])}
    disc = {k: {"expected": CANONICAL[k], "found": found[k]} for k in CANONICAL if CANONICAL[k] != found[k]}
    return found, disc


def historical_metrics():
    out = {"baselines_seed42": {}, "heads": {}}
    for arch in ARCHS:
        for ds in DATASETS_:
            from src.stage11.evaluate import historical_base
            h = load_json(historical_base(arch, ds), {})
            if h:
                out["baselines_seed42"][f"{arch}|{ds}"] = {
                    sp: {k: h["splits"][sp]["settings"]["none"][k] for k in ("mIoU", "OA", "mAcc", "macro_F1")}
                    for sp in ("validation", "heldout")}
    for exp in ("E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"):
        for ds in DATASETS_:
            for s in SEEDS:
                m = load_json(OUT_UGL / exp / ds / f"seed{s}" / "metrics.json", {})
                if m:
                    out["heads"][f"{exp}|{ds}|{s}"] = {"val_primary": m["primary"], "best_epoch": m["best_epoch"],
                                                       "E0_val": m["E0"]["mIoU"], "config_hash": m["config_hash"]}
    return out


def environment():
    import numpy as np
    import torch
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__, "platform": platform.platform(),
           "hostname": platform.node(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "gpu_snapshot": gpu_snapshot()}
    try:
        env["cpu"] = [l for l in open("/proc/cpuinfo") if l.startswith("model name")][0].split(":")[1].strip()
        env["ram_GB"] = int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]) / 2 ** 20
        env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                       capture_output=True, text=True).stdout.strip()
    except Exception as e:  # pragma: no cover
        env["error"] = str(e)
    return env


def protocol():
    found, disc = verify_canonical()
    return {
        "stage": "stage11", "frozen": now(),
        "datasets": {"Toronto3D": {"development": ["L001", "L003", "L004"], "heldout": ["L002"]},
                     "ParisLille3D": {"development": ["Lille1_1", "Lille1_2", "Paris"], "heldout": ["Lille2"]}},
        "heldout_exposure": "L002 / Lille2 were already inspected in Stages 08-10; Stage 11 EXTENDS evaluation on these "
                            "scenes and is NOT an untouched final test. No Stage 11 decision (hyper-parameter, "
                            "threshold, architecture, checkpoint) uses held-out results.",
        "input": "XYZ only; no RGB / intensity / external data / pretrained weights",
        "selection": "validation only (historical rules of every model family)",
        "evaluation": "raw-point resolution via raw_to_sub, ignore label 255 excluded (Stage 08 metrics)",
        "seeds": {"historical": [42], "new": NEW_SEEDS},
        "11A": {"head_sizes": [1024, 4096, 16384, 65536], "fixed_blocks": [4096, 16384, 65536],
                "fixed_support_margin_m": 10.0, "head_warmup": 10, "head_timed": 50, "fixed_warmup": 10,
                "fixed_timed": 30, "e2e_warm": {"warmup": 1, "timed": 5}, "e2e_cold_processes": 3,
                "precision": "bf16 autocast (historical inference precision)", "batch": "single batch",
                "methods": ["E0", "E1", "E2 (head only)", "E3_CPAR", "LG_CPAR"],
                "contention_policy": "prefer a window without foreign GPU compute processes; otherwise run last and "
                                     "flag every row with the recorded contention"},
        "11B": {"architectures": ARCHS, "matrix": "6 x 2 datasets x seeds {42 (existing), 123, 2027}",
                "rule": "the seed is the only intentional change; historical training command / config per family; "
                        "OOM recovery = historical policy (halve batch, double accumulation, recorded)",
                "aggregation": "sample mean and sample SD (ddof=1) over the 3 seeds; min, max, range, individual"},
        "11C": {"variants": VARIANTS, "matched_seeds": "head seed = backbone seed",
                "reuse": "PointNet++ seed-42 LG / NEUTRAL heads = Stage 07 Revised seed-42 runs",
                "feature_taps": FEATURE_TAP,
                "adapter": "identity if D == 128 else one nn.Linear(D, 128) after training-split z-score",
                "canonical_found_in_configs": found, "canonical_discrepancies": disc,
                "reference": "matched unrefined reference = top-1 of the same cached base logits",
                "protocols": {"PointNet2_MSG": "multipass_r2", "others": "native coverage inference (BASE)"}},
        "11D": {"corruptions": CORRUPTIONS, "corruption_seeds": [42, 123, 2027], "density_cell_m": DENSITY_CELL_M,
                "occlusion_radius_m": OCCLUSION_RADIUS_M, "scope": "held-out L002 / Lille2; PointNet++ seed-42 family "
                "(E0, E1, E2, E3-CPAR, LG-CPAR)", "support": "same retained labelled raw points for clean vs corrupted",
                "formulae": {"absolute_degradation_pp": "100*(clean mIoU - corrupted mIoU)",
                             "relative_retention_pct": "100 * corrupted mIoU / clean mIoU"}},
        "completion": "STAGE11_COMPLETED only if 11A verified, 36/36 baselines valid, 36/36 primary LG-CPAR "
                      "combinations valid, mandatory 11D done, historical artifacts unchanged, tables generated, "
                      "verification passed; otherwise STAGE11_PARTIAL_COMPLETE",
    }


def run_audit(log=print):
    out = R11 / "audits"
    if (out / "AUDIT_STAGE00_10.json").exists() and (out / "INTEGRITY_BEFORE.json").exists():
        log("audit exists; not overwritten")
        return
    log("auditing ...")
    hc, hper = code_hash(HISTORICAL_CODE)
    fc, fper = code_hash(FROZEN_CODE)
    ckpts = {}
    for arch in ARCHS:
        for ds in DATASETS_:
            p = baseline_ckpt(arch, ds, 42)
            st = load_json(p.parent.parent / "status.json", {})
            ckpts[f"{arch}|{ds}|42"] = {"path": rel(p), "sha256": sha256_file(p), "status": st.get("status"),
                                        "config_sha256": text_sha(p.parent.parent / "config.yaml")}
    heads = {}
    for exp in ("E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR"):
        for ds in DATASETS_:
            for s in SEEDS:
                p = OUT_UGL / exp / ds / f"seed{s}" / "checkpoints/best.pth"
                st = load_json(p.parent.parent / "status.json", {})
                heads[f"{exp}|{ds}|{s}"] = {"path": rel(p), "sha256": sha256_file(p) if p.exists() else None,
                                            "status": st.get("status"), "config_hash": st.get("config_hash")}
    splits = {}
    for p in sorted(glob.glob(str(PROJECT_ROOT / "datasets/processed/*/*/split.npy"))):
        splits[rel(p)] = sha256_file(p)
    completed = sorted(rel(Path(p).parent) for p in glob.glob(str(OUT_PW / "*/*/status.json"))
                       + glob.glob(str(OUT9 / "*_seed42/status.json")) + glob.glob(str(OUT_UGL / "E*/*/seed*/status.json"))
                       if load_json(p, {}).get("status") == "COMPLETED")
    local_git = load_json(R11 / "audits/LOCAL_GIT.json", {})
    found, disc = verify_canonical()
    final_method = {"name": "LG-CPAR (static, Stage 07 Revised E4_LG_CPAR)", "config": "configs/ugl_net/E4_LG_CPAR.yaml",
                    "trainer": "src/ugl_net/cpar/trainer.py (CPARRun)", "model": "src/ugl_net/cpar/model.py (CPARRefiner)",
                    "prior_bank": "outputs/ugl_net/cpar_knowledge/llm/<ds>_bank.json (frozen; content hash verified on load)",
                    "not_used": ["E5_Dynamic / E6_Dynamic_* (Stage 07B dynamic CPAR)",
                                 "Stage 06/06D LLM-teacher distillation (rejected)"],
                    "operating_point": "5 % gate, threshold 0.5 (Stage 08 OPS['P'])",
                    "canonical_found": found, "canonical_discrepancies": disc,
                    "matched_neutral_control": "E3_CPAR (neutral bank = zero prior), identical otherwise"}
    audit = {"created": now(), "local_git": local_git, "remote_is_git_repo": False,
             "historical_code_sha256": hc, "historical_code_files": hper,
             "stage11_frozen_code_sha256": fc, "stage11_frozen_code_files": fper,
             "baseline_checkpoints_seed42": ckpts, "refinement_heads": heads, "dataset_split_sha256": splits,
             "completed_experiment_dirs": completed, "historical_metrics": historical_metrics(),
             "final_proposed_method": final_method, "environment": environment(),
             "banks": {k: sha256_file(p) for k, p in ((Path(p).name + "|" + Path(p).parent.name, p) for p in
                                                       glob.glob(str(OUT_UGL / "cpar_knowledge/*/*_bank.json")))},
             "configs": {rel(p): text_sha(p) for p in sorted(glob.glob(str(PROJECT_ROOT / "configs/**/*.yaml"),
                                                                        recursive=True))}}
    save_json(out / "AUDIT_STAGE00_10.json", audit)
    save_json(out / "INTEGRITY_BEFORE.json", integrity_snapshot())
    proto = protocol()
    proto["stage11_frozen_code_sha256"] = fc
    proto["historical_code_sha256"] = hc
    pp = R11 / "configs/STAGE11_PROTOCOL.json"
    save_json(pp, proto)
    save_json(R11 / "configs/STAGE11_PROTOCOL.sha256.json", {"file": rel(pp), "sha256": sha256_file(pp),
                                                              "frozen": proto["frozen"]})
    log(f"audit done: {len(ckpts)} baseline ckpts, {len(heads)} heads, {len(splits)} split files; "
        f"canonical discrepancies: {disc or 'none'}")
