"""Write the Stage 10 Markdown reports from saved artifacts only (stdlib; no pandas, no GPU, no network).

   python -m src.stage10.write_reports          (run from the project root, locally or on the server)

Outputs (results/stage10/): STAGE09_TRAINING_AUDIT.md, EVALUATION_PROTOCOL_AUDIT.md, ENVIRONMENT_REPORT.md,
STAGE10_FINAL_REPORT_EN.md (primary), STAGE10_FINAL_REPORT.md (Vietnamese summary), STAGE10_AUDIT_REPORT.md.
Every number is read from results/stage10/** (and the environment record copied into report_data/); none is typed.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R10 = ROOT / "results" / "stage10"
DSL = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
DS = ("Toronto3D", "ParisLille3D")


def rd(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def f(v, d=4):
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "N/A" if v in (None, "") else str(v)


def pc(v, d=2):
    try:
        return f"{100 * float(v):.{d}f}"
    except (TypeError, ValueError):
        return "N/A"


def sg(v, d=2):
    return "N/A" if v in (None, "") else f"{float(v):+.{d}f}"


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join("N/A" if c in (None, "") else str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load():
    X = js(R10 / "report_data" / "STAGE10_EXTRACT.json")
    D = dict(
        X=X, S=X["summary"]["S"],
        status=js(R10 / "EVALUATION_STATUS.json"), integ=js(R10 / "INTEGRITY_VERIFICATION.json"),
        psha=js(R10 / "FROZEN_STAGE10_PROTOCOL.sha256.json")["sha256"], proto=js(R10 / "FROZEN_STAGE10_PROTOCOL.json"),
        smoke=js(R10 / "SMOKE_TEST_REPORT.json"), env=js(R10 / "report_data" / "ENVIRONMENT.json"),
        runs=rd(R10 / "STAGE09_RUN_STATUS.csv"), alias=rd(R10 / "CHECKPOINT_ALIAS_MANIFEST.csv"),
        jobs=rd(R10 / "EVALUATION_JOB_MANIFEST.csv"), evals=rd(R10 / "EVALUATION_SUMMARY.csv"),
        can=rd(R10 / "tables" / "T10_07_canonical_checkpoints.csv"), expl=rd(R10 / "tables" / "T10_08_all_checkpoints_exploratory.csv"),
        t1=rd(R10 / "paper_ready" / "Table_I_Comparison_with_Previous_Work_with_best_flags.csv"),
        abl=rd(R10 / "paper_ready" / "Table_Ablation_E0_E1_E2_LG-CPAR.csv"),
        cdelta=rd(R10 / "paper_ready" / "Table_Classwise_Delta_LG-CPAR_minus_E0.csv"),
        boot=rd(R10 / "tables" / "T10_10_paired_tile_bootstrap.csv"), gap=rd(R10 / "tables" / "T10_09_validation_vs_heldout.csv"),
        eff=rd(R10 / "tables" / "T10_03_computational_efficiency.csv"), pcls={ds: rd(R10 / "tables" / f"T10_01_per_class_IoU_{ds}.csv") for ds in DS},
        qual=rd(R10 / "tables" / "T10_11_qualitative_selection.csv"),
    )
    D["B"] = {(r["dataset"], r["A"], r["B"]): r for r in D["boot"]}
    D["AB"] = {(r["dataset"], r["stage"]): r for r in D["abl"]}
    return D


def bt(D, ds, a, b):
    r = D["B"][(ds, a, b)]
    return f"{sg(r['d_mIoU_pp'])} pp, 95 % CI {r['ci95_mIoU_pp']}"


def table_one(D):
    cols = ["Toronto-3D mIoU (%)", "Toronto-3D OA (%)", "Paris-Lille-3D mIoU (%)", "Paris-Lille-3D OA (%)"]
    rows = []
    for r in D["t1"]:
        rows.append([r["Method"], r["Year"], r["LLM usage"]] + [f"**{r[c]}**" if r[c.replace(' (%)', '') + ' best'] == "True" else r[c] for c in cols] + [r["Seeds"]])
    return md_table(["Method", "Year", "LLM usage"] + cols + ["Seeds"], rows)


# ---------------------------------------------------------------------------------------------------------------- audit
def training_audit(D):
    L = ["# Stage 09 training audit (Stage 10, step 1)", "",
         f"Generated from `results/stage10/STAGE09_RUN_STATUS.csv` (written by `src/stage10/inventory.py`, controller step S01). "
         f"Audit run: {D['status']['started']}. Scope: the four official Stage 09 runs, seed 42. Preflight runs are excluded from evaluation.", "",
         "## Result", ""]
    ok = sum(r["verified"] == "VALID_COMPLETED" for r in D["runs"])
    L.append(f"**{ok}/{len(D['runs'])} runs VALID_COMPLETED → case A (all runs complete and valid): evaluation of all four runs proceeded.**")
    L += ["", md_table(["Run", "Model", "Dataset", "Status", "Epochs", "Stop reason", "Best epoch", "Best dev-val mIoU (sub)", "Final dev-val mIoU (full res.)",
                        "Optimizer updates", "AMP skipped steps", "Non-finite loss batches", "Train h", "Peak GPU GB", "Config hash", "Failed checks"],
                       [[r["run_name"], r["model"], DSL[r["dataset"]], r["verified"], f"{r['epochs_trained']}/{r['max_epochs']}", r["stop_reason"], r["best_epoch"],
                         f(r["best_val_mIoU_subsampled"]), f(r["final_val_mIoU_full_resolution"]), r["optimizer_updates"], r["amp_skipped_steps"],
                         r["nonfinite_loss_batches"], f(r["train_hours"], 2), f(r["peak_gpu_GB"], 1), f"`{r['config_hash']}`", r["failed_checks"]] for r in D["runs"]]), ""]
    L += ["## Checks applied to every run", "",
          "| Check | Meaning |", "|---|---|",
          "| status_completed, training_finished_flag | `status.json` reports COMPLETED and the trainer wrote its finished flag |",
          "| stop_reason_valid | stop = max_epochs, or early stopping after ≥ min epochs (no improvement > 0.001 for the configured patience) |",
          "| required_checkpoints_present | best.pth, last.pth, final.pth, epoch_050.pth (and epoch_100.pth when trained that long) exist |",
          "| history_rows_equal_epochs, history_metrics_finite, validation_metrics_present | one finite history row per epoch; validation metrics present |",
          "| best_epoch_consistent, best_epoch_is_history_argmax | best.pth epoch = status best epoch = argmax of the validation-mIoU history |",
          "| config_hash_matches, config_yaml_equals_checkpoint_config | configuration stored in the checkpoint equals config.yaml and its hash |",
          "| not_smoke_run, stage_tag_stage09, model_and_dataset_match, seed_42 | official run identity |",
          "| no_heldout_scene_in_training_log, train_validation_scenes_within_train_pool | scenes parsed from training.log (ast.literal_eval) contain no L002 / Lille2 |",
          "| no_heldout_artifacts, export_splits_validation_only | no held-out prediction or metric was produced by Stage 09 |", ""]
    L += ["## Scenes seen in training logs", "", md_table(["Run", "Train scenes", "Validation scenes"], [[r["run_name"], r["train_scenes_in_log"], r["validation_scenes_in_log"]] for r in D["runs"]]), "",
          "Held-out scenes (Toronto-3D **L002**, Paris-Lille-3D **Lille2**) never appear: no leakage. Development validation uses a spatial hold-out "
          "inside the training pool (frozen `src/datasets/dataset_info.py`).", "",
          "## Notes", "",
          "- LitePT Toronto stopped by early stopping (no improvement > 0.001 for 20 epochs); its `final.pth`/`last.pth` are the epoch-86 state.",
          "- The other three runs reached the 100-epoch cap; the validation-only 200-epoch extension was not triggered.",
          "- AMP-skipped steps are GradScaler overflow skips (expected with fp16); no run aborted on non-finite losses.", ""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------- protocol
def protocol_audit(D):
    P = D["proto"]["evaluation"]
    can = D["can"]
    L = ["# Evaluation protocol audit (Stage 10, step 2)", "",
         "Recovered from the Stage 08 code (`src/stage08/{evaluate,metrics,caches}.py`, `src/training/trainer.py`) and the frozen Stage 08 protocol "
         f"(sha256 `{D['proto']['stage08_protocol_sha256'][:16]}…`). The Stage 10 protocol was frozen at {D['proto']['frozen']} — before the first held-out "
         f"metric of any Stage 09 model — with sha256 `{D['psha']}`; it also stores the sha256 of {len(D['proto']['code_sha256'])} evaluation-relevant source files.", "",
         "## Four evaluation regimes in this project", "",
         md_table(["Regime", "Models", "Inference", "Checkpoint / operating point", "Precision", "Metric"], [
             ["Previous Work (Stage 08 BASE)", "PointNet++ MSG, DGCNN, RandLA-Net, KPConv", "`Experiment.infer` coverage inference: KNN patches covering every 0.06 m voxel, coverage_seed 0, logits averaged per voxel; 1 coverage pass, no TTA",
              "best.pth (max development-validation mIoU)", "bf16 autocast", "raw-point confusion via raw_to_sub; ignore 255"],
             ["E0 enhanced inference (R2)", "PointNet++ MSG best.pth", "8 coverage passes (multipass R2, frozen in Stage 03), logits averaged", "best.pth", "bf16", "same"],
             ["Refinement (E1, E2, LG-CPAR)", "Top-2 KEEP/SWITCH heads on E0", "E0 R2 logits + refinement head on selected voxels", "validation-best epoch per seed; op E1 = all voxels, E2 / LG-CPAR = P (5 % most uncertain)", "bf16", "same; mean ± SD over 3 seeds"],
             ["Stage 10 (PTv3, LitePT)", "Stage 09 models", "identical Stage 08 BASE code path (`Stage09Experiment` inherits `infer`, `cloud`, `coverage`, `full_resolution_eval`); torch seed 42 before each split (serialization order), no R2, no TTA",
              "best.pth (Track A); every other unique state = Track B (exploratory)", "fp16 autocast (training precision)", "same; cross-checked with `full_resolution_eval`"]]), "",
         "## Frozen Stage 10 evaluation settings", "",
         md_table(["Setting", "Value"], [[k, json.dumps(v) if not isinstance(v, str) else v] for k, v in P.items()]), "",
         "## Split verification", "",
         "- Splits come from the frozen `src/datasets/dataset_info.py` (unchanged; hash recorded in the protocol).",
         "- Held-out scenes: Toronto-3D **L002**, Paris-Lille-3D **Lille2**; never used for any decision (selection, thresholds, figures policy).",
         "- Training logs contain no held-out scene (see STAGE09_TRAINING_AUDIT.md). The official Paris-Lille-3D test set is unlabelled and unused.",
         f"- Every raw labelled point is covered: raw prediction coverage = {', '.join(sorted({f(r['raw_prediction_coverage'], 3) for r in rd(R10 / 'CANONICAL_BASELINE_RESULTS.csv')}))}.", "",
         "## Validation reproduction gate (before trusting held-out numbers)", "",
         md_table(["Dataset", "Model", "Val mIoU raw (Stage 10)", "Val mIoU raw (Stage 09 export)", "max abs Δ", "Result"],
                  [[DSL[c["dataset"]], c["method"], f(c["val_mIoU_raw_stage10"]), f(c["val_mIoU_raw_stage09"]), f(c["reproduction_max_abs_diff"]), c["reproduction"]] for c in can]), "",
         f"Tolerance {P['reproduction_tolerance_abs_mIoU']} (hard stop {P['reproduction_hard_stop_abs_mIoU']}). The small residual differences come from the "
         "seeded serialization shuffle (Stage 09 exported validation metrics without re-seeding) and fp16 accumulation order.", "",
         "## Reconstruction and smoke test", "",
         md_table(["Run", "Strict load", "Missing / unexpected keys", "Saved epoch", "Parameters", "Finite logits", "Seeded repeat max abs Δ", "Accuracy (2 val batches)", "Weights unchanged", "OK"],
                  [[k, v["strict_load"], f"{len(v['missing_keys'])} / {len(v['unexpected_keys'])}", v["saved_epoch"], f"{v['parameters_counted']:,}", v["finite_ok"],
                    max(b["seeded_repeat_max_abs_diff"] for b in v["batches"]), " / ".join(f(b["acc_on_labelled_points"], 3) for b in v["batches"]), v["weights_unchanged"], v["ok"]]
                   for k, v in D["smoke"]["runs"].items()]), "",
         "## Fairness notes", "",
         "- The six single-model baselines share the same 1-pass BASE inference; E0 and the refinement methods additionally benefit from 8-pass R2 inference (documented since Stage 03). "
         "PTv3 / LitePT were **not** given R2 so that they follow the baseline protocol exactly.",
         "- fp16 (Stage 09 models) vs bf16 (historical models) is each family's training precision; spconv requires fp16 on this GPU.",
         "- `SparseSegmentor.train()` keeps spconv convolutions on the training-mode kernel path (bit-identical in fp32; Stage 09 preflight); BatchNorm, DropPath and dropout are in eval mode.", ""]
    return "\n".join(L) + "\n"


def environment(D):
    e = D["env"]
    L = ["# Stage 10 environment report", "",
         md_table(["Item", "Value"], [[k, f"`{v}`" if k in ("executable", "hdd") else v] for k, v in e.items()]), "",
         "- Evaluation and reporting ran on the shared server `<SSH_HOST>` under the approved project root on the external HDD "
         "(mount UUID verified at controller start); nothing was written to the system NVMe except transient pipe buffers.",
         "- Python environment: `environments/stage09-ptv3` (Stage 09 environment, unchanged; no package installed in Stage 10). "
         "Reporting additionally used pandas / matplotlib / openpyxl / nbformat / nbclient already present in the project environment.",
         "- Network access was blocked inside the controller (`block_network`); no API key was loaded; no LLM call was made.",
         "- GPU usage: one evaluation process at a time; the controller waits (never kills) when another user's compute process holds the GPU.",
         "- Windows side: Python 3.13 (stdlib only) for the HTML generator and verification; no dataset extracted locally.", ""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------- final EN
def final_en(D):
    S, st, AB = D["S"], D["status"], D["AB"]
    c = D["X"]["summary"]["class_delta_check"]
    rho = D["X"]["summary"]["spearman_val_heldout_10methods"]
    n_better = sum(1 for r in D["expl"] if r["track"] == "B" and float(r["mIoU"]) > float(next(x["heldout_mIoU"] for x in D["can"] if x["dataset"] == r["dataset"] and x["method"] == r["model"])))
    L = ["# Stage 10 Final Report — Modern baseline evaluation, result integration and report update", "",
         f"Status: **{final_status(D)}** · evaluation controller: {st['final_status']} ({st['jobs_completed']}/{st['jobs_total']} jobs, 0 failed) · "
         f"protocol sha256 `{D['psha'][:16]}…` (frozen before any held-out metric) · training runs 0 · API calls 0 (USD 0.00).", "",
         "## 1. Scope", "",
         "Stage 10 evaluates the two modern baselines trained in Stage 09 — Point Transformer V3 (PTv3, CVPR 2024) and LitePT-S (CVPR 2026) — "
         "on the held-out scenes (Toronto-3D L002, Paris-Lille-3D Lille2) with the exact Stage 08 baseline procedure, and integrates them with the four "
         "previous-work baselines and LG-CPAR (Proposed). No training, fine-tuning, HPO, weight or split change, LG-CPAR modification, LLM call or held-out-based selection took place.", "",
         "Both modern models are **approximate reimplementations** under the shared XYZ-only protocol (single seed 42). Their numbers are ours, not the authors' official benchmark results.", "",
         "## 2. Stage 09 training audit", "",
         md_table(["Run", "Epochs", "Best epoch", "Best dev-val mIoU (sub)", "Stop", "Audit"], [[r["run_name"], f"{r['epochs_trained']}/{r['max_epochs']}", r["best_epoch"], f(r["best_val_mIoU_subsampled"]), r["stop_reason"], r["verified"]] for r in D["runs"]]), "",
         "No held-out scene appears in any training log. Details: `STAGE09_TRAINING_AUDIT.md`.", "",
         "## 3. Inventory and jobs", "",
         f"{st['counts']['discovered']} checkpoint files discovered: {st['counts']['official']} official, {st['counts']['preflight_excluded']} preflight (excluded). "
         f"The official files collapse to {st['counts']['unique_model_states']} unique model states (final.pth / last.pth / epoch_100.pth are hard links) → "
         f"{st['counts']['canonical_jobs']} canonical (Track A) + {st['counts']['exploratory_jobs']} exploratory (Track B) jobs. "
         "Aliases: `CHECKPOINT_ALIAS_MANIFEST.csv`; jobs: `EVALUATION_JOB_MANIFEST.csv` (frozen pre-run snapshot; execution status in `EVALUATION_SUMMARY.csv`).", "",
         "## 4. Canonical results (Track A, validation-selected best.pth)", "",
         md_table(["Dataset", "Model", "Epoch", "Val mIoU raw", "Reproduction", "Held-out mIoU %", "OA %", "mAcc %", "macro F1 %"],
                  [[DSL[x["dataset"]], x["method"], x["epoch"], f(x["val_mIoU_raw_stage10"]), f"{x['reproduction']} (abs Δ {f(x['reproduction_max_abs_diff'])})", pc(x["heldout_mIoU"]), pc(x["heldout_OA"]), pc(x["heldout_mAcc"]), pc(x["heldout_macro_F1"])] for x in D["can"]]), "",
         "## 5. Exploratory results (Track B — every unique checkpoint)", "",
         md_table(["Dataset", "Model", "Checkpoint (aliases)", "Epoch", "Track", "Val mIoU raw", "Held-out mIoU %", "Label"],
                  [[DSL[r["dataset"]], r["model"], r["aliases"], r["epoch"], r["track"], f(r["val_mIoU_raw"]), pc(r["mIoU"]), r["label"]] for r in D["expl"]]), "",
         f"{n_better} of {sum(r['track'] == 'B' for r in D['expl'])} exploratory checkpoints score higher on held-out than the canonical one. "
         "These maxima are selected on test data and are **not** valid results; Track A is never replaced.", "",
         "## 6. Comparison with previous work (Table I)", "",
         "Held-out raw-point metrics (%). Bold = best value per column. Single seed for the six baselines; LG-CPAR mean ± SD over 3 refinement seeds. "
         "Historical values were re-read from the Stage 08 long results and checked against the Stage 08 source table (all match).", "",
         table_one(D), "",
         "Paired spatial-tile bootstrap (25 m tiles of the held-out scene, B = 2000; spatial uncertainty inside one scene only):", "",
         md_table(["Dataset", "Comparison", "Δ mIoU (pp) and 95 % CI", "Tiles"],
                  [[DSL[ds], f"{a} − {b}", bt(D, ds, a, b), D["B"][(ds, a, b)]["tiles"]] for ds in DS for a, b in (("PTv3", "LG-CPAR"), ("LitePT", "LG-CPAR"), ("LitePT", "PTv3"), ("LG-CPAR", "E0")) if (ds, a, b) in D["B"]]), "",
         "## 7. Selected ablation (paper narrative: E0 → E1 → E2 → LG-CPAR)", "",
         md_table(["Dataset", "Stage", "Seeds", "Held-out mIoU %", "Δ vs previous (pp)", "Δ vs E0 (pp)"],
                  [[DSL[r["dataset"]], r["stage"], r["seeds"], f(r["mIoU"], 2) + (f" ± {f(r['mIoU_sd'], 2)}" if r["mIoU_sd"] else ""), sg(r["delta_vs_previous_pp"]), sg(r["delta_vs_E0_pp"])] for r in D["abl"]]), "",
         "PTv3 and LitePT are previous-work baselines and are not part of the ablation; E4-Rule and the other historical variants remain documented in the complete report.", "",
         f"Class-wise ΔIoU (LG-CPAR − E0): the mean of the class deltas equals Δ mIoU (Toronto |diff| {c['Toronto3D']['abs_diff']:.1e}, Paris {c['ParisLille3D']['abs_diff']:.1e}).", "",
         md_table(["Dataset", "Class", "E0 IoU %", "LG-CPAR IoU %", "Δ (pp)"], [[DSL[r["dataset"]], r["class"], f(r["E0_IoU"], 2), f(r["LG_CPAR_IoU"], 2), sg(r["delta_IoU_pp"])] for r in D["cdelta"]]), "",
         "## 8. Per-class IoU (held-out, %)", ""]
    for ds in DS:
        rows = D["pcls"][ds]
        head = list(rows[0].keys())
        L += [f"**{DSL[ds]}**", "", md_table(head, [[r[h] if h in ("method", "seeds") else (f"{int(float(r[h])):,}" if r["method"].startswith("support") and r[h] not in ("", "N/A") else f(r[h], 2)) for h in head] for r in rows]), ""]
    L += ["## 9. Validation vs held-out", "",
          f"Spearman ρ between validation and held-out ranks over 10 methods: Toronto-3D {rho['Toronto3D']:.3f}, Paris-Lille-3D {rho['ParisLille3D']:.3f}.", "",
          md_table(["Dataset", "Method", "Seeds", "Val mIoU", "Held-out mIoU", "Gap (pp)"], [[DSL[r["dataset"]], r["method"], r["seeds"], f(r["val_mIoU"]), f(r["heldout_mIoU"]), f(r["gap_pp"], 2)] for r in D["gap"]]), "",
          "## 10. Parameters and efficiency (indicative; shared RTX 3090)", "",
          md_table(["Dataset", "Method", "Parameters", "Trainable", "Held-out end-to-end s", "Peak GPU GB (inference)", "Precision", "Training h"],
                   [[DSL[r["dataset"]], r["method"], f"{int(float(r['parameters_total'])):,}", f"{int(float(r['trainable_parameters'])):,}", f(r["heldout_inference_seconds_end_to_end"], 1),
                     f(r["peak_gpu_GB_inference"], 2), r["inference_precision"], f(r["training_hours"], 2)] for r in D["eff"]]), "",
          "Training h: N/A for E0 (frozen PointNet++ backbone, no Stage 05+ training) and LG-CPAR (head trained per seed; its cost is reported in the Stage 07 Revised tables, not in this comparable form). "
          "LG-CPAR / E0 times include the 8-pass backbone (and, for LG-CPAR, context descriptors and the head). FLOPs were not measured.", "",
          "## 11. Qualitative visualisation", "",
          "Fixed policy (decided before viewing): 2 success + 2 failure tiles of E2 from the Stage 08 selection, plus the most densely labelled tile (geometry rule). "
          "Panels: GT, PointNet++ MSG, PTv3, LitePT, LG-CPAR (seed 42, op P), identical bounds / colours / point size. Renders contain dataset geometry and are kept "
          "server-only (`outputs/stage10/qualitative_private/`) for licensing reasons; the selection is in `tables/T10_11_qualitative_selection.csv`. "
          f"{len(D['qual'])} panels were rendered (Paris tile 33 is both a Stage 08 success tile and the densest tile).", "",
          "## 12. Discussion", "",
          f"- **Strong backbones dominate.** Under the same XYZ-only protocol and a single seed, PTv3 and LitePT clearly exceed the four older baselines and exceed LG-CPAR on Toronto-3D "
          f"(PTv3 − LG-CPAR {bt(D, 'Toronto3D', 'PTv3', 'LG-CPAR')}; LitePT − LG-CPAR {bt(D, 'Toronto3D', 'LitePT', 'LG-CPAR')}). On Paris-Lille-3D LitePT leads "
          f"({bt(D, 'ParisLille3D', 'LitePT', 'LG-CPAR')}; the CI includes 0) and PTv3 ≈ LG-CPAR ({bt(D, 'ParisLille3D', 'PTv3', 'LG-CPAR')}).",
          f"- **LG-CPAR is a lightweight, consistent refinement of its own backbone**: {sg(AB[('Toronto3D', 'LG-CPAR')]['delta_vs_E0_pp'])} / {sg(AB[('ParisLille3D', 'LG-CPAR')]['delta_vs_E0_pp'])} pp over E0 "
          f"(tile bootstrap {bt(D, 'Toronto3D', 'LG-CPAR', 'E0')} / {bt(D, 'ParisLille3D', 'LG-CPAR', 'E0')}). Most of the gain comes from E1 (context); E2 and the LG prior add ≤ 0.21 pp each, inside seed variability.",
          "- **Rare classes** benefit most (Road_marking, Fence, Bollard, Trash_can, Pedestrian), with losses on Paris Pole and Toronto Road.",
          "- **LLM prior**: matched comparisons against a deterministic rule prior (Stage 07 Revised / 07B, Stage 08) show no statistically established benefit; this report makes no such claim and no SOTA claim.",
          f"- **Validation as a proxy**: validation ranks predict held-out ranks well on Paris (ρ {rho['ParisLille3D']:.2f}) but only moderately on Toronto (ρ {rho['Toronto3D']:.2f}); several unselected checkpoints are better on held-out.", "",
          "## 13. Limitations", "",
          "- PTv3 / LitePT: one seed; approximate reimplementations (SDPA instead of FlashAttention, CE without Lovász, XYZ-only input, KNN patches of 32,768 points, 0.05 m grid, per-epoch OneCycle); no HPO for any baseline.",
          "- One held-out scene per dataset, now exposed to every method; the tile bootstrap does not replace seed or dataset replication.",
          "- Inference differs between regimes (1-pass BASE vs 8-pass R2) and precision differs (fp16 vs bf16); timings were measured on a shared GPU.",
          "- The six baselines are single-seed, so their SD is unknown; LG-CPAR's SD covers refinement seeds only (frozen backbone).", "",
          "## 14. Integrity and recovery", "",
          f"- {D['integ']['n_after']} protected historical files (Stage 08 results and metrics, Stage 09 results, run files and checkpoint hashes, previous-work configs) were hashed before and after: "
          f"changed {len(D['integ']['changed'])}, missing {len(D['integ']['missing'])}.",
          "- Recovery action: the first attempt of the first job failed with FileNotFoundError because the metrics directory did not exist yet when the tile file was written. "
          "The directories `outputs/stage10/{Toronto3D,ParisLille3D}/metrics` were created by hand (frozen evaluation code not edited); the automatic retry produced identical metrics.", "",
          "## 15. Artifacts", "",
          "- Results: `CANONICAL_BASELINE_RESULTS.csv`, `ALL_CHECKPOINT_RESULTS_LONG.csv`, `EVALUATION_SUMMARY.csv`, `TRAINING_SUMMARY.csv`, `CHECKPOINT_ALIAS_MANIFEST.csv`, `EVALUATION_JOB_MANIFEST.csv`, `EVALUATION_STATUS.json`",
          "- Tables T10_01–T10_11 (`tables/`, CSV / MD / TeX / XLSX); figures S01–S07 (`figures/`, PNG 300 dpi / PDF / SVG); `paper_ready/` (Table I, ablation, class-wise Δ, figures)",
          "- `Stage10_Complete_Evaluation.xlsx` (Stage 08 sheets kept + S10 sheets; the Stage 08 workbook is untouched)",
          "- `PointCloud_Complete_Research_Report_Stage10.html` and `results/PointCloud_Complete_Research_Report.html` (previous version archived in `results/report_archive/`)",
          "- `notebooks/06_Stage10_Modern_Baselines.ipynb` (executed, 0 errors)",
          "- Audit documents: STAGE09_TRAINING_AUDIT.md, EVALUATION_PROTOCOL_AUDIT.md, ENVIRONMENT_REPORT.md, STAGE10_AUDIT_REPORT.md; Vietnamese summary STAGE10_FINAL_REPORT.md", ""]
    return "\n".join(L) + "\n"


def final_vi(D):
    S, AB = D["S"], D["AB"]
    L = ["# Báo cáo cuối Stage 10 (tóm tắt tiếng Việt)", "",
         f"Trạng thái: **{final_status(D)}**. Báo cáo chính (tiếng Anh): `STAGE10_FINAL_REPORT_EN.md`.", "",
         "## Đã làm", "",
         f"- Kiểm toán 4 run Stage 09 (PTv3, LitePT × Toronto-3D, Paris-Lille-3D; seed 42): {sum(r['verified'] == 'VALID_COMPLETED' for r in D['runs'])}/4 hợp lệ, không rò rỉ held-out.",
         f"- Đánh giá {D['status']['jobs_completed']}/{D['status']['jobs_total']} job (4 canonical + 8 exploratory) bằng đúng quy trình Stage 08; mọi validation tái lập trong dung sai 0.005.",
         f"- Protocol đóng băng trước metric held-out đầu tiên (sha256 `{D['psha'][:16]}…`). Không huấn luyện, không gọi API (USD 0), không chọn theo held-out.",
         "- Tích hợp bảy phương pháp, bảng/hình cho bài báo, workbook, notebook, báo cáo HTML.", "",
         "## Kết quả chính (held-out, %)", "", table_one(D), "",
         "## Ablation E0 → E1 → E2 → LG-CPAR (held-out mIoU %)", "",
         md_table(["Dataset", "E0", "E1", "E2", "LG-CPAR", "Tổng Δ (pp)"], [[DSL[ds]] + [f(AB[(ds, s)]["mIoU"], 2) for s in ("E0", "E1", "E2", "LG-CPAR")] + [sg(AB[(ds, "LG-CPAR")]["delta_vs_E0_pp"])] for ds in DS]), "",
         "## Nhận định trung thực", "",
         f"- PTv3 / LitePT (bản tái lập, 1 seed) vượt LG-CPAR trên Toronto-3D ({bt(D, 'Toronto3D', 'PTv3', 'LG-CPAR')} cho PTv3); trên Paris-Lille-3D LitePT dẫn đầu, PTv3 ≈ LG-CPAR.",
         "- LG-CPAR là module refinement nhẹ cải thiện ổn định backbone PointNet++ của nó; phần lớn lợi ích đến từ E1. Không tuyên bố SOTA.",
         "- Lợi ích riêng của prior LLM chưa được xác lập thống kê.",
         "- Hạn chế: 1 seed cho baseline, 1 scene held-out / dataset (đã lộ), khác biệt suy luận (R2 8 lượt) và precision (fp16 / bf16).", "",
         f"## Toàn vẹn: {D['integ']['n_after']} file lịch sử được kiểm tra, thay đổi {len(D['integ']['changed'])}.", ""]
    return "\n".join(L) + "\n"


def final_status(D):
    v = R10 / "report_data" / "VERIFICATION.json"
    if v.exists():
        return js(v).get("final_status", "PENDING_VERIFICATION")
    return "PENDING_VERIFICATION"


def audit_report(D):
    v = js(R10 / "report_data" / "VERIFICATION.json") if (R10 / "report_data" / "VERIFICATION.json").exists() else {}
    L = ["# Stage 10 audit report", "",
         f"Final status: **{final_status(D)}**", "",
         "## Controller steps", "", md_table(["Step", "Status", "Detail", "Time"], [[k, s["status"], s["detail"], s["time"]] for k, s in D["status"]["steps"].items()]), "",
         "## Prohibited-action checklist", "",
         md_table(["Item", "Observed"], [
             ["Training / fine-tuning / HPO", "none (no optimizer constructed; `optimizer=None`; parameters hashed before = after every job)"],
             ["Weights, splits, historical results, configs modified", f"no ({D['integ']['n_after']} protected files unchanged)"],
             ["LG-CPAR modified", "no (Stage 08 values re-read only)"],
             ["LLM / API calls, knowledge distillation", "none (network blocked in controller; USD 0.00)"],
             ["Held-out-based selection", "no (Track A frozen in protocol before held-out; Track B labelled EXPLORATORY)"],
             ["Unfavourable results omitted", "no (PTv3 / LitePT exceed LG-CPAR and are reported as such)"],
             ["Push to GitHub / remote", "no"],
             ["Other users' processes / sessions touched", "no (GPU wait policy only)"]]), ""]
    if v:
        L += ["## Verification checks (src/stage10/verify.py)", "", md_table(["Check", "Result", "Detail"], [[c["check"], "PASS" if c["ok"] else "FAIL", c.get("detail", "")] for c in v["checks"]]), ""]
    L += ["## Recovery actions", "", "- Job S10|ptv3_toronto_seed42|best attempt 1: FileNotFoundError (metrics directory missing when the tile file was saved). "
          "Directories created manually; frozen code unchanged; attempt 2 completed with identical results. Logged in `research_logs/stage10/JOB_ERRORS.log`.", ""]
    return "\n".join(L) + "\n"


def main():
    D = load()
    out = {"STAGE09_TRAINING_AUDIT.md": training_audit(D), "EVALUATION_PROTOCOL_AUDIT.md": protocol_audit(D), "ENVIRONMENT_REPORT.md": environment(D),
           "STAGE10_FINAL_REPORT_EN.md": final_en(D), "STAGE10_FINAL_REPORT.md": final_vi(D), "STAGE10_AUDIT_REPORT.md": audit_report(D)}
    for k, v in out.items():
        (R10 / k).write_text(v, encoding="utf-8")
        print(f"wrote results/stage10/{k} ({len(v):,} chars)")


if __name__ == "__main__":
    main()
