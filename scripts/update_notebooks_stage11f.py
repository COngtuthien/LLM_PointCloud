"""Append the Stage 11F sections to notebooks 03 (execution) and 04 (results) and execute ONLY the new cells.

Previous versions are archived first (notebooks/archive/*_pre_stage11f.ipynb). Every earlier cell (Stages 05-11) and its
outputs are kept unchanged. The new cells only read finished Stage 11F artifacts (results/stage11f/...): no training,
no GPU, no LLM call. Re-running replaces only the Stage 11F section.

Usage (server, project root): environments/lidar-pt24/bin/python scripts/update_notebooks_stage11f.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
MARK = "<!-- stage11f-section -->"

SETUP = r'''import os, json
from pathlib import Path
p = Path.cwd()
while not (p / "results" / "stage11f").exists() and p != p.parent:
    p = p.parent
os.chdir(p)
import pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
T = lambda n: pd.read_csv(f"results/stage11f/tables/{n}.csv")
FIG = lambda n: display(Image(filename=f"results/stage11f/figures/{n}_preview.png")) if Path(f"results/stage11f/figures/{n}_preview.png").exists() else print("figure not available:", n)
print("project root:", p)'''


def md(s):
    return nbformat.v4.new_markdown_cell(s)


def code(s):
    return nbformat.v4.new_code_cell(s)


def cells_03():
    return [
        md(MARK + "\n---\n# Stage 11F - single-pass inference, Selective Context equivalence, controlled benchmark: "
           "execution\n\nNo training, no checkpoint change, no LLM call. One restart-safe controller "
           "(`src/stage11f/controller.py`, tmux `lidar_Stage11F`) ran: single-pass caches (SPX), "
           "accuracy (ACC), Full/Selective equivalence (EQUIV, EQUIVPIPE), then controlled timing units that only start "
           "on an uncontended GPU (HEAD, FWD, FIX, WARM, COLD)."),
        code(SETUP),
        code('s = json.load(open("results/stage11f/STAGE11F_STATUS.json")); print(json.dumps(s, indent=1))'),
        code('st = json.load(open("results/stage11f/manifests/STATE.json"))\n'
             'rows = [{"job": j, "status": v["status"], "attempts": v["attempts"], "deferrals": v.get("deferrals", 0),'
             ' "seconds": round(v.get("seconds", 0))} for j, v in st["jobs"].items()]\n'
             'df = pd.DataFrame(rows); print(df.status.value_counts()); display(df.head(40))'),
        md("## Single-pass caches reproduce the stored BASE predictions"),
        code('display(T("F11_single_pass_cache_checks"))'),
        md("## Multipass recomputation vs historical numbers"),
        code('r = T("F12_multipass_reproduction_check"); print("rows", len(r), "| exact", int(r["exact (<1e-9)"].sum()),'
             ' "| max abs diff", r["abs diff"].max()); display(r.head(20))'),
        md("## Contended (discarded and repeated) timing measurements"),
        code('display(T("F05c_invalid_contended_measurements").head(30))'),
    ]


def cells_04():
    return [
        md(MARK + "\n---\n# Stage 11F - results\n\nTables from `results/stage11f/tables`, figures from "
           "`results/stage11f/figures`. Heads were trained on multipass features: single-pass rows are an "
           "inference-only transfer. Timing = controlled, uncontended GPU, seed-42 checkpoints."),
        code(SETUP),
        md("## Key answers and final comparison"),
        code('txt = open("results/stage11f/STAGE11F_FINAL_REPORT_EN.md", encoding="utf-8").read()\n'
             'k = txt[txt.find("## Key answers"):]; display(Markdown(k[:k.find("\\n| ")]))\n'
             'display(T("F16_final_comparison")); display(T("F18_speedups")); display(T("F19_accuracy_runtime_tradeoff"))'),
        md("## Table F01 - overall accuracy"), code('display(T("F01_overall_accuracy"))'),
        md("## Single-pass vs multipass (matched) and refinement vs matched E0"),
        code('display(T("F00_matched_single_vs_multipass_accuracy")); display(T("F00b_refinement_vs_matched_reference"))'),
        code('FIG("FigF02_single_vs_multipass_accuracy")'),
        md("## Table F03 - single-pass versus multipass"), code('display(T("F03_single_vs_multipass")); FIG("FigF01_single_vs_multipass_runtime")'),
        md("## Table F04 - Full vs Selective Context"),
        code('display(T("F04_full_vs_selective_context")); display(T("F13a_equivalence_descriptor_levels")); '
             'display(T("F13c_equivalence_production_pipeline")); FIG("FigF06_full_vs_selective_context")'),
        md("## Table F02 - computational efficiency"),
        code('display(T("F02_computational_efficiency")); FIG("FigF04_end_to_end_runtime"); FIG("FigF03_previous_work_latency"); '
             'FIG("FigF05_accuracy_runtime_tradeoff")'),
        md("## Runtime components, head-only, forward-only, fixed-input, cold"),
        code('display(T("F09_runtime_component_breakdown")); FIG("FigF07_runtime_breakdown")\n'
             'display(T("F06_refinement_head_only_latency")); display(T("F07_backbone_forward_only_latency"))\n'
             'display(T("F08_fixed_input_pipeline_latency")); display(T("F10_cold_inference"))\n'
             'display(T("F17_full_scene_runtime_statistics"))'),
        md("## Research-question answers (computed from the tables)"),
        code('txt = open("results/stage11f/STAGE11F_FINAL_REPORT_EN.md", encoding="utf-8").read()\n'
             'display(Markdown(txt[txt.find("## Research questions"):]))'),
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
    e = update("03_UGLNet_Training.ipynb", cells_03(), "03_UGLNet_Training_pre_stage11f.ipynb")
    e += update("04_UGLNet_Results.ipynb", cells_04(), "04_UGLNet_Results_pre_stage11f.ipynb")
    sys.exit(1 if e else 0)
