"""Build and execute notebooks/05_Final_Evaluation.ipynb (S19).

The notebook only LOADS saved Stage 08 artifacts (results/stage08/{tables,figures,*.json,*.md}); it never trains,
never runs GPU inference, never needs API credentials and writes nothing outside its own output cells.
python -m src.stage08.notebook
"""
from __future__ import annotations

import nbformat
from nbclient import NotebookClient

from src.stage08.common import PROJECT_ROOT

NB = PROJECT_ROOT / "notebooks" / "05_Final_Evaluation.ipynb"

SETUP = r'''import json, os, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display
ROOT = Path.cwd()
while not (ROOT / "results" / "stage08").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
R8 = ROOT / "results" / "stage08"; TAB = R8 / "tables"; FIG = R8 / "figures"
pd.set_option("display.max_columns", 60); pd.set_option("display.width", 220); pd.set_option("display.precision", 4)
def table(name, query=None, cols=None):
    p = TAB / f"{name}.csv"
    if not p.exists():
        display(Markdown(f"_Table `{name}` not available in this checkout._")); return None
    d = pd.read_csv(p)
    if query: d = d.query(query, engine="python")
    if cols: d = d[[c for c in cols if c in d.columns]]
    display(d.reset_index(drop=True))
def fig(name, width=900):
    p = FIG / f"{name}.png"
    display(Image(filename=str(p), width=width) if p.exists() else Markdown(f"_Figure `{name}` not available._"))
def md_file(name, max_chars=None):
    p = R8 / name
    t = p.read_text(encoding="utf-8") if p.exists() else f"_{name} not available yet._"
    display(Markdown(t[:max_chars] if max_chars else t))
def js(name):
    p = R8 / name
    return json.loads(p.read_text()) if p.exists() else {}
summary = js("STAGE08_SUMMARY.json"); proto = js("FROZEN_STAGE08_PROTOCOL.json")
integrity = js("INTEGRITY_VERIFICATION.json")
print("results:", R8)
print("protocol sha256:", js("FROZEN_STAGE08_PROTOCOL.sha256.json").get("sha256"))
print("final status:", integrity.get("final_status", "pending"))'''

SECTIONS = [
    ("1. Research objective",
     "Stage 08 is an **evaluation-only** stage: every trained model, seed and valid checkpoint of the project is evaluated "
     "on the held-out scenes (Toronto-3D **L002**, Paris-Lille-3D **Lille2**) with one frozen protocol. No training, no "
     "fine-tuning, no API calls (USD 0.00), no new thresholds. **Track A** = the E2 configuration preselected on "
     "validation before Stage 08; **Track B** = exploratory evaluation of every checkpoint (post-hoc maxima are labelled "
     "EXPLORATORY).",
     'print(json.dumps(proto.get("scope", {}), indent=1)); print(json.dumps(proto.get("tracks", {}), indent=1))'),
    ("2. Dataset splits", "Frozen splits (src/datasets/dataset_info.py); 0.06 m voxels, ignore label 255.",
     'table("T01_dataset_split_summary")'),
    ("3. Model and checkpoint inventory",
     "Every checkpoint file was discovered, hashed and de-duplicated by (dataset, architecture, sha256 of all parameters "
     "and buffers). Smoke / unit-test / preflight artifacts are excluded with a reason.",
     'inv = js("STAGE08_CHECKPOINT_INVENTORY.json"); print(json.dumps(inv.get("summary", {}), indent=1)[:3000])\n'
     'table("T02_model_inventory")'),
    ("4. Evaluation protocol",
     "Protocol frozen (SHA-256 + private git commit on the server) **before** the first new held-out metric.",
     'for k in ("inference", "operating_points", "canonical_operating_point", "statistics", "oracle", "ranking_rules"):\n'
     '    print(k, "->", json.dumps(proto.get(k), indent=1)[:1500])'),
    ("5. Previous Work reproduction",
     "Local re-implementations (seed 42, XYZ only), not official pretrained models. best.pth held-out values had been "
     "reported historically; Stage 08 reproduces them with the original inference code and adds last.pth.",
     'table("T04_reproduction")'),
    ("6. Main held-out results",
     "Validation-selected checkpoint per seed, canonical operating point (E1 ungated; other heads 5 % gate, 0.5).",
     'table("T05_primary_heldout_comparison")\nfig("F01_Toronto3D_heldout_mIoU"); fig("F02_ParisLille3D_heldout_mIoU"); fig("F03_heldout_OA")'),
    ("7. All seed results", "", 'table("T06_per_seed_heldout")\nfig("F04_seed_variability_delta_E0")'),
    ("8. All checkpoint results", "Every trained checkpoint (initial snapshots are diagnostic only).",
     'table("T12b_checkpoint_epoch_detail")\nfig("F09_epoch_vs_heldout")'),
    ("9. Validation-selected checkpoint comparison", "Table A — the prospective choice.",
     'table("T08_tableA_validation_selected")\ntable("T11_T12_checkpoint_categories")'),
    ("10. Exploratory best-seed comparison", "**EXPLORATORY** post-hoc maxima over held-out results.",
     'table("T09_tableB_best_heldout_seed")\nfig("F05_best_seed")'),
    ("11. Exploratory best-checkpoint comparison", "**EXPLORATORY**; OA/F1 belong to the ranked checkpoint.",
     'table("T10_tableC_best_heldout_checkpoint")\ntable("T10b_best_OA_checkpoint")\ntable("T10c_best_macroF1_checkpoint")\nfig("F06_best_checkpoint")'),
    ("12. Mean and standard deviation",
     "Sample SD over 3 refinement seeds (one frozen backbone per dataset: refinement variability only).",
     'table("T07_mean_sd", cols=["dataset","method","n_seeds","mIoU_mean","mIoU_sd","mIoU_median","mIoU_min","mIoU_max","mIoU_best_seed","mIoU_worst_seed","OA_mean","OA_sd"])\n'
     'table("T16_paired_differences")'),
    ("13. Validation-to-held-out generalization", "",
     'table("T17_generalization")\nprint(json.dumps(summary.get("rank_correlation"), indent=1))\nfig("F07_validation_vs_heldout"); fig("F08_method_ranking")'),
    ("14. Toronto detailed analysis", "Official 8-class mIoU; the 7-class value excluding Road_marking is supplementary.",
     'table("T18_per_class_IoU_Toronto3D")\ntable("T21_toronto_seven_class")\ntable("T20_confusion_summary", query="dataset == \'Toronto3D\'")\n'
     'fig("F10_per_class_IoU_Toronto3D"); fig("F11_confusion_Toronto3D", 1100); fig("F15_toronto_road_marking")'),
    ("15. Paris detailed analysis", "",
     'table("T18_per_class_IoU_ParisLille3D")\ntable("T20_confusion_summary", query="dataset == \'ParisLille3D\'")\n'
     'fig("F10_per_class_IoU_ParisLille3D"); fig("F11_confusion_ParisLille3D", 1100)'),
    ("16. Static CPAR analysis", "E3 (neutral prior), E4-Rule, E4-LG versus E2.",
     'table("T16_paired_differences", query="comparison.str.contains(\'E3|E4\')", cols=None)'),
    ("17. Dynamic CPAR analysis", "", 'table("T14_static_vs_dynamic")\nfig("F16_static_vs_dynamic")'),
    ("18. LLM contribution analysis",
     "GPT-derived priors (frozen banks, no new API calls) versus rule-based and neutral priors, on held-out AND validation.",
     'table("T15_rule_vs_gpt")\ntable("T29_semantic_prior_diagnostics")\nfig("F17_rule_vs_gpt")'),
    ("19. Beneficial and harmful corrections", "Raw-point accounting of switched voxels.",
     'table("T22_switches")\nfig("F13_beneficial_harmful"); fig("F14_candidate_pairs_E2")\n'
     '_ = table("T23_candidate_pairs", query="method == \'E2\' and gated_voxels > 100")'),
    ("20. Oracle analysis", "Ground-truth-informed diagnostics; not models and not achievable bounds.",
     'table("T25_oracle_potential")\ntable("T26_oracle_gap")\nfig("F18_oracle")'),
    ("21. Computational efficiency", "", 'table("T27_efficiency")\ntable("T28_decision_matrix")\n'
     'fig("F19_params_vs_mIoU"); fig("F20_latency_vs_mIoU"); fig("F21_pareto"); fig("F12_OA_mIoU_tradeoff")'),
    ("22. Research limitations", "", 'md_file("SCIENTIFIC_LIMITATIONS.md")'),
    ("23. Final research direction options", "Options only — no direction is selected or implemented by Stage 08.",
     'md_file("FINAL_RESEARCH_DIRECTION_OPTIONS.md")\nprint(json.dumps({k: integrity.get(k) for k in ("final_status", "ledger_unchanged", "api_spend_usd_stage08", "training_runs_stage08")}, indent=1))'),
]


def build():
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    cells = [nbformat.v4.new_markdown_cell(
        "# 05 — Final evaluation (Stage 08): comprehensive held-out evaluation\n\n"
        "This notebook reads the saved Stage 08 artifacts in `results/stage08/` only. It does not train, does not run GPU "
        "inference, does not call any API and needs no credentials. Restricted point-cloud geometry renders are not "
        "included. Notebooks 01–04 are unchanged."),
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
    errs = [c for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    nbformat.write(nb, NB)
    print(f"notebook executed: {len(nb.cells)} cells, errors {len(errs)} -> {NB}")
    if errs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
