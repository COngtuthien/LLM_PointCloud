"""Append the Stage 11 sections to notebooks 03 (training) and 04 (results) and execute ONLY the new cells.

The previous notebook versions are archived first (notebooks/archive/*_pre_stage11.ipynb). Earlier cells and their
outputs are left untouched (they document Stages 05-08). The new cells only read finished Stage 11 artifacts
(results/stage11/...): no training, no GPU, no LLM call. Re-running this script replaces the Stage 11 section.

Usage (server, project root): environments/lidar-pt24/bin/python scripts/update_notebooks_stage11.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
MARK = "<!-- stage11-section -->"

SETUP = r'''import os, json, glob
from pathlib import Path
p = Path.cwd()
while not (p / "results" / "stage11").exists() and p != p.parent:
    p = p.parent
os.chdir(p)
import pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 80)
T = lambda n: pd.read_csv(f"results/stage11/tables/{n}")
FIG = lambda n: display(Image(filename=f"results/stage11/figures/{n}_preview.png"))
print("project root:", p)'''


def md(s):
    c = nbformat.v4.new_markdown_cell(s)
    return c


def code(s):
    return nbformat.v4.new_code_cell(s)


def cells_03():
    return [
        md(MARK + "\n---\n# Stage 11 — Extended evaluation: protocol, execution and training audit\n\n"
           "Stage 11 adds four studies:\n\n"
           "- **11A:** standardized latency.\n"
           "- **11B:** multi-seed training of the six previous-work backbones (seeds 42/123/2027).\n"
           "- **11C:** LG-CPAR and the Neutral-Prior control on every backbone.\n"
           "- **11D:** corruption robustness (PointNet++ seed-42 family).\n\n"
           "It ran as one restart-safe controller (`src/stage11/controller.py`) in tmux.\n\n"
           "These cells only read the finished artifacts."),
        code(SETUP),
        md("## S11.1 Frozen protocol"),
        code('pr = json.load(open("results/stage11/configs/STAGE11_PROTOCOL.json"))\n'
             'print(json.dumps({k: pr[k] for k in ("stage", "frozen", "datasets", "input", "selection", "seeds")}, indent=1)[:3000])\n'
             'print("sha256 record:", json.load(open("results/stage11/configs/STAGE11_PROTOCOL.sha256.json")))'),
        md("## S11.2 Controller manifest: 264 jobs"),
        code('st = json.load(open("results/stage11/manifests/STATE.json"))\n'
             'print("counts:", st["counts"], "| started", st["started"], "| last update", st["updated"])\n'
             'jobs = pd.DataFrame([{"job": k, "type": k.split("|")[0], **{x: v.get(x) for x in ("status", "attempts", "seconds", "finished")}} for k, v in st["jobs"].items()])\n'
             'display(jobs.groupby(["type", "status"]).size().unstack(fill_value=0))\n'
             'print("new backbone training (11B): %d runs, %.1f GPU-h" % ((jobs.type == "TRAIN").sum(), jobs[jobs.type == "TRAIN"].seconds.sum() / 3600))'),
        md("## S11.3 Per-run training audit\n\nThe audit lists, for each run:\n\n"
           "- final and best epoch;\n- the logged stopping reason;\n- training time;\n- checkpoint;\n"
           "- BASE availability;\n- whether any evaluation is duplicated.\n\n"
           "Checkpoints are selected by best validation mIoU only."),
        code('a = T("T11E_13_run_audit.csv")\n'
             'display(a[["backbone", "dataset", "seed", "origin", "final_epoch", "best_epoch", "stopping_reason", "training_hours", "BASE_validation", "BASE_heldout", "rows_in_T11B_02", "rows_in_T11C_04", "heads_evaluated"]])\n'
             'print("runs:", len(a), "| missing/duplicated evaluations:", int(((a.rows_in_T11B_02 != 1) | (a.rows_in_T11C_04 != 1)).sum()))'),
        code('display(T("T11B_06_training_efficiency.csv")[["architecture", "dataset", "training_hours_mean", "training_hours_sd", "best_epoch_mean", "total_epochs_mean", "peak_train_gpu_GB_mean"]])'),
        md("## S11.4 Refinement heads (LG-CPAR and Neutral Prior) on every backbone\n\n"
           "Heads use the frozen Stage 07 knowledge banks; no new LLM prior and no online call.\n\n"
           "The head seed equals the backbone seed. Canonical settings: train pool 0.1, gate 5 %, threshold 0.5."),
        code('display(T("T11C_02_experiment_manifest.csv").head(12))\n'
             'display(T("T11C_01_backbone_feature_interfaces.csv")[["backbone", "feature_layer", "native_dim", "adapter", "adapter_parameters", "inference_protocol"]])'),
        md("## S11.5 Operational GPU-scheduling amendment (2026-12-23)\n\n"
           "The amendment affects only the remaining LitePT / Paris / seed-2027 HEAD and HEVAL jobs.\n"
           "It is a memory-aware admission rule, not a scientific change."),
        code('txt = open("results/stage11/audits/GPU_SCHEDULING_AMENDMENT.md", encoding="utf-8").read()\n'
             'display(Markdown(txt[:4000]))'),
        md("## S11.6 Independent verification"),
        code('v = json.load(open("results/stage11/audits/VERIFICATION.json"))\n'
             'print(v["counts"])\n'
             'display(pd.DataFrame(v["checks"]).groupby(["group", "status"]).size().unstack(fill_value=0))\n'
             'display(T("T11E_12_verification_fail_analysis.csv"))'),
        md("## S11.7 Reproduction\n\n"
           "Run these on the server, from the project root:\n\n"
           "```\n"
           "tmux new-session -d -s <TMUX_SESSION> \"bash scripts/run_stage11.sh\"   # restart-safe controller\n"
           "bash scripts/status_stage11.sh                                                    # progress\n"
           "environments/stage09-ptv3/bin/python -c \"from src.stage11.report import build_all; build_all()\"  # reports only\n"
           "```"),
    ]


def cells_04():
    return [
        md(MARK + "\n---\n# Stage 11 — Final results\n\n"
           "Every table below is read from `results/stage11/tables`; every figure is the preview PNG of\n"
           "`results/stage11/figures`. Units are % or pp unless a column says otherwise.\n\n"
           "Interpretation lives in:\n\n"
           "- `STAGE11_COMPLETE_REPORT.md` (Vietnamese);\n"
           "- `STAGE11_COMPLETE_REPORT_EN.md` (English);\n"
           "- `STAGE11_PAPER_RECOMMENDATIONS.md`."),
        code(SETUP),
        md("## S11R.1 Status"),
        code('s = json.load(open("results/stage11/STAGE11_STATUS.json"))\n'
             'print(s["status"]); print(json.dumps(s["criteria"], indent=1)); print("verification", s["verification_counts"])'),
        md("## S11R.2 Previous-work comparison (6 backbones × 3 seeds, single-pass BASE)"),
        code('display(T("T11E_01_previous_work_comparison.csv"))\nFIG("Fig11B_01_mIoU_mean_std"); FIG("Fig11B_04_seed_variability")'),
        code('ind = T("T11B_02_individual_seed_results.csv"); display(ind)'),
        md("## S11R.3 Historical LG-CPAR ablation\n\n"
           "This is the Stage 08 protocol: one PointNet++ backbone with three head seeds.\n"
           "It is not pooled with the Stage 11 seeds."),
        code('display(T("T11E_02_historical_ablation.csv").drop(columns=["heldout_mIoU_mean", "protocol"]))\n'
             'display(T("T11E_03_historical_dynamic_supplementary.csv").drop(columns=["heldout_mIoU_mean", "protocol"]))'),
        md("## S11R.4 Cross-backbone generalization\n\n"
           "Columns: matched baseline, Neutral Prior, LG-CPAR, and the paired differences."),
        code('c = T("T11E_05_cross_backbone_compact.csv"); display(c[c.split == "heldout"]); display(c[c.split == "validation"])\n'
             'FIG("Fig11C_02_cross_backbone_delta_mIoU"); FIG("Fig11C_01_cross_backbone_mIoU")'),
        code('ps = T("T11E_04_cross_backbone_per_seed.csv"); display(ps[ps.split == "heldout"])'),
        md("## S11R.5 Independent contribution of the language-generated prior"),
        code('l = T("T11E_06_llm_contribution.csv"); display(l[l.scope != "cell"]); display(l[l.scope == "cell"])\n'
             'FIG("FigS11_01_llm_contribution")'),
        code('pc = T("T11E_07_llm_contribution_per_class.csv"); display(pc[pc.backbone.isna()] if "backbone" in pc else pc)\n'
             'FIG("FigS11_02_classwise_delta_Toronto3D"); FIG("FigS11_02_classwise_delta_ParisLille3D")'),
        md("## S11R.6 Runtime, latency, Full vs Selective Context"),
        code('display(T("T11E_08_runtime_summary.csv")); display(T("T11E_09_selective_context_equivalence_status.csv"))\n'
             'FIG("FigS11_03_full_vs_selective_runtime"); FIG("Fig11A_03_latency_scaling"); FIG("FigS11_05_accuracy_runtime_tradeoff"); FIG("FigS11_04_model_size_cost")'),
        md("## S11R.7 Robustness (PointNet++ seed-42 family, 3 corruption seeds)"),
        code('r = T("T11E_10_robustness_per_severity.csv"); display(r)\n'
             'FIG("Fig11D_05_robustness_summary")\n'
             'for f in ("Fig11D_01_noise_robustness", "Fig11D_02_dropout_robustness", "Fig11D_03_density_robustness", "Fig11D_04_occlusion_robustness"): FIG(f)'),
        md("## S11R.8 Corrected vs newly introduced errors"),
        code('e = T("T11E_11_corrected_vs_introduced_errors.csv"); display(e[(e.split == "heldout") & (e.variant == "LG")])\n'
             'FIG("FigS11_06_corrected_vs_introduced_errors")'),
        md("## S11R.9 Figure-value verification and conclusions"),
        code('fc = json.load(open("results/stage11/audits/FIGURE_VALUE_CHECK.json")); print({k: fc[k] for k in ("n_checks", "n_failed", "max_abs_diff", "tolerance")})\n'
             'display(Markdown(open("results/stage11/STAGE11_EXECUTIVE_SUMMARY.md", encoding="utf-8").read()))'),
    ]


def update(name, new_cells, archive_name):
    path = NB / name
    arch = NB / "archive" / archive_name
    arch.parent.mkdir(exist_ok=True)
    if not arch.exists():
        shutil.copy2(path, arch)
    nb = nbformat.read(path, as_version=4)
    keep = []
    for c in nb.cells:
        if c.cell_type == "markdown" and MARK in "".join(c.source):
            break
        keep.append(c)
    tmp = nbformat.v4.new_notebook(cells=new_cells, metadata=nb.metadata)
    NotebookClient(tmp, timeout=600, kernel_name=nb.metadata.get("kernelspec", {}).get("name", "python3"),
                   resources={"metadata": {"path": str(NB)}}).execute()
    errs = [i for i, c in enumerate(tmp.cells) if c.cell_type == "code" and any(o.get("output_type") == "error"
                                                                                for o in c.get("outputs", []))]
    nb.cells = keep + tmp.cells
    nbformat.write(nb, path)
    print(f"{name}: kept {len(keep)} cells, appended {len(tmp.cells)}, execution errors in new cells: {errs}")
    return errs


if __name__ == "__main__":
    e = update("03_UGLNet_Training.ipynb", cells_03(), "03_UGLNet_Training_pre_stage11.ipynb")
    e += update("04_UGLNet_Results.ipynb", cells_04(), "04_UGLNet_Results_pre_stage11.ipynb")
    sys.exit(1 if e else 0)
