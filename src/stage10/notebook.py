"""Build and execute notebooks/06_Stage10_Modern_Baselines.ipynb.

The notebook only LOADS saved Stage 09 / Stage 10 / Stage 08 artifacts (CSV / JSON / PNG); it never trains, never runs
GPU inference, needs no API credentials and writes nothing outside its own output cells. Absolute paths are never
printed (the notebook is synced to Windows).   python -m src.stage10.notebook
"""
from __future__ import annotations

import nbformat
from nbclient import NotebookClient

from src.stage10.common import PROJECT_ROOT

NB = PROJECT_ROOT / "notebooks" / "06_Stage10_Modern_Baselines.ipynb"

SETUP = r'''import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display
ROOT = Path.cwd()
while not (ROOT / "results" / "stage10").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
R10 = ROOT / "results" / "stage10"; R9 = ROOT / "results" / "stage09"; R8 = ROOT / "results" / "stage08"
TAB = R10 / "tables"; PAP = R10 / "paper_ready"; FIG = R10 / "figures"
pd.set_option("display.max_columns", 60); pd.set_option("display.width", 220); pd.set_option("display.precision", 4)
def csv(p, query=None, cols=None):
    p = Path(p)
    if not p.exists():
        display(Markdown(f"_`{p.name}` not available in this checkout._")); return None
    d = pd.read_csv(p)
    if query: d = d.query(query, engine="python")
    if cols: d = d[[c for c in cols if c in d.columns]]
    display(d.reset_index(drop=True)); return d
def fig(p, width=900):
    p = Path(p)
    display(Image(filename=str(p), width=width) if p.exists() else Markdown(f"_`{p.name}` not available._"))
def js(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
S = js(R10 / "report_data" / "STAGE10_SUMMARY.json")
status = js(R10 / "EVALUATION_STATUS.json")
print("evaluation status:", status.get("final_status"), "| jobs", status.get("jobs_completed"), "/", status.get("jobs_total"))
print("protocol sha256 (frozen before held-out):", js(R10 / "FROZEN_STAGE10_PROTOCOL.sha256.json").get("sha256"))'''

SECTIONS = [
    ("1. Scope",
     "Stage 10 evaluates the two modern baselines trained in Stage 09 — **Point Transformer V3** (PTv3, CVPR 2024) and "
     "**LitePT** (LitePT-S, CVPR 2026) — with the exact Stage 08 procedure used for PointNet++ MSG, DGCNN, RandLA-Net and "
     "KPConv (coverage inference + raw-point metrics). Evaluation and reporting only: no training, fine-tuning, API call "
     "or held-out-based selection. Both models are **approximate reimplementations** under the shared XYZ-only protocol "
     "(single seed 42); their numbers are not the authors' official benchmark results.",
     'print(json.dumps({k: v for k, v in S.get("inventory_counts", {}).items()}, indent=1))'),
    ("2. Implementation choices of PTv3 and LitePT",
     "Architecture adaptations (FlashAttention → PyTorch SDPA, XYZ-only input, linear head, weighted CE without Lovász, "
     "spconv training-mode kernel path, KNN patches of 32,768 points) are documented in "
     "`results/stage09/IMPLEMENTATION_REPORT.md`. Configuration comparison of the six baselines:",
     'csv(TAB / "T10_05_training_configuration_comparison.csv")'),
    ("3. Stage 09 training audit",
     "All four official runs were verified from status files, checkpoint states, histories and logs (stop policy, finite "
     "metrics, config hashes, no held-out scene in the training logs, not a smoke run).",
     'csv(R10 / "STAGE09_RUN_STATUS.csv", cols=["run_name", "verified", "epochs_trained", "stop_reason", "best_epoch", '
     '"best_val_mIoU_subsampled", "train_hours", "peak_gpu_GB", "failed_checks"])'),
    ("4. Effective configuration of one run",
     "The configuration stored inside each checkpoint equals `outputs/stage09/<run>/config.yaml` (audited).",
     'import yaml\np = ROOT / "outputs" / "stage09" / "ptv3_toronto_seed42" / "config.yaml"\n'
     'print(yaml.safe_dump(yaml.safe_load(p.read_text()), sort_keys=False)[:2500] if p.exists() else '
     '"config.yaml is kept on the server (outputs/stage09); see T10_05 above")'),
    ("5. Training curves", "Development-validation mIoU (sub-resolution) and losses; ◆ = validation-selected best.pth.",
     'fig(FIG / "S05_training_curves_PTv3_LitePT.png")'),
    ("6. Checkpoints and evaluation jobs",
     "Every discovered checkpoint (official + excluded preflight) and the de-duplicated evaluation jobs.",
     'csv(R10 / "EVALUATION_JOB_MANIFEST.csv", cols=["job_id", "track", "aliases", "epoch", "val_mIoU_subsampled_training", '
     '"checkpoint_sha256"])'),
    ("7. Track A — canonical validation-selected results",
     "Selection frozen before any held-out metric; the Stage 10 validation pass reproduces the Stage 09 validation "
     "metric within the frozen tolerance (0.005 mIoU).",
     'csv(TAB / "T10_07_canonical_checkpoints.csv")'),
    ("8. Table I — comparison with previous work (seven methods)",
     "Held-out raw-point metrics (%). Single seed for the six baselines; LG-CPAR mean ± SD over 3 refinement seeds.",
     'csv(PAP / "Table_I_Comparison_with_Previous_Work_with_best_flags.csv")\nfig(FIG / "S01_seven_method_mIoU.png")\n'
     'fig(FIG / "S02_seven_method_OA.png")'),
    ("9. Per-class IoU",
     "Toronto-3D (8 classes) and Paris-Lille-3D (9 classes).",
     'csv(TAB / "T10_01_per_class_IoU_Toronto3D.csv")\nfig(FIG / "S06_per_class_IoU_Toronto3D.png")\n'
     'csv(TAB / "T10_01_per_class_IoU_ParisLille3D.csv")\nfig(FIG / "S06_per_class_IoU_ParisLille3D.png")'),
    ("10. Confusion matrices of the new baselines", "", 'fig(FIG / "S07_confusion_PTv3_LitePT.png", width=800)'),
    ("11. Paired spatial-tile bootstrap",
     "25 m tiles of the held-out scene, B = 2000 (Stage 08 procedure). This measures spatial uncertainty inside ONE "
     "scene, not seed or dataset replication.", 'csv(TAB / "T10_10_paired_tile_bootstrap.csv")'),
    ("12. Track B — all checkpoints (EXPLORATORY)",
     "The best held-out checkpoint is selected on the test data and is therefore NOT a valid result; it never replaces "
     "Track A.", 'csv(TAB / "T10_08_all_checkpoints_exploratory.csv")'),
    ("13. Validation vs held-out", "", 'd = csv(TAB / "T10_09_validation_vs_heldout.csv")\n'
                                        'print("Spearman (10 methods):", S.get("spearman_val_heldout_10methods"))'),
    ("14. Selected ablation (E0 → E1 → E2 → LG-CPAR)",
     "PTv3 / LitePT are previous-work baselines and are not part of this sequence.",
     'csv(PAP / "Table_Ablation_E0_E1_E2_LG-CPAR.csv")\nfig(PAP / "Fig_Ablation_E0_E1_E2_LG-CPAR.png")'),
    ("15. Class-wise IoU change LG-CPAR − E0",
     "Mean of the class deltas equals the mIoU delta (all classes present in the held-out ground truth).",
     'csv(PAP / "Table_Classwise_Delta_LG-CPAR_minus_E0.csv")\nprint(json.dumps(S.get("class_delta_check"), indent=1))\n'
     'fig(PAP / "Fig_Classwise_IoU_Delta_Toronto3D.png", 500)\nfig(PAP / "Fig_Classwise_IoU_Delta_ParisLille3D.png", 500)'),
    ("16. Computational efficiency",
     "Shared RTX 3090; precisions differ (fp16 vs bf16); indicative only. FLOPs were not measured.",
     'csv(TAB / "T10_03_computational_efficiency.csv")\nfig(FIG / "S03_parameter_counts.png", 600)\n'
     'fig(FIG / "S04_inference_efficiency.png")'),
    ("17. Reproducing the paper-ready artifacts",
     "All tables / figures are regenerated (CPU, no inference) by `bash scripts/run_stage10.sh report` on the server; "
     "the evaluation itself by `bash scripts/run_stage10.sh start` (skips verified completed jobs).",
     'print("\\n".join(sorted(p.name for p in PAP.iterdir())))'),
]


def build():
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    cells = [nbformat.v4.new_markdown_cell(
        "# Stage 10 — Modern baseline evaluation (PTv3, LitePT) and seven-method comparison\n\n"
        "This notebook reads saved artifacts only (`results/stage10`, `results/stage09`). It does not train, does not "
        "run GPU inference and needs no credentials. Restricted point-cloud geometry renders are not included. "
        "Notebooks 01–05 are unchanged."),
        nbformat.v4.new_code_cell(SETUP)]
    for title, text, code in SECTIONS:
        cells.append(nbformat.v4.new_markdown_cell(f"## {title}\n\n{text}".strip()))
        cells.append(nbformat.v4.new_code_cell(code))
    nb.cells = cells
    return nb


def main():
    nb = build()
    NotebookClient(nb, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(PROJECT_ROOT / "notebooks")}}).execute()
    errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    nbformat.write(nb, NB)
    print(f"notebook executed: {len(nb.cells)} cells, errors {len(errs)} -> notebooks/{NB.name}")
    if errs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
