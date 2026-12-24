"""Append the Stage 12 sections to notebooks 03 (execution) and 04 (results); only the new cells are executed. Earlier cells and
outputs stay unchanged; the previous versions are archived once in notebooks/archive. Reads finished artifacts only."""
from __future__ import annotations

import sys

import update_notebooks_stage11f as U

U.MARK = "<!-- stage12-section -->"
SETUP = U.SETUP.replace("stage11f", "stage12")
md, code = U.md, U.code


def cells_03():
    return [md(U.MARK + "\n---\n# Stage 12 - ablation and sensitivity: execution\n\nFrozen backbones and multipass_r2 caches. Controller: "
               "`src/stage12/controller.py`. No LLM call."), code(SETUP),
            code('s = json.load(open("results/stage12/EXECUTION_STATUS.json")); print(json.dumps(s, indent=1))'),
            code('st = json.load(open("results/stage12/manifests/STATE.json"))["jobs"]\ndisplay(pd.DataFrame([{"job": k, "status": v["status"], "attempts": v["attempts"], "minutes": round(v.get("seconds", 0) / 60, 1)} for k, v in st.items()]))'),
            md("## Reuse map and epochs"), code('display(T("REUSE_MAP")); display(T("HEAD_TRAINING_RUNS"))'),
            md("## Retraining noise"), code('display(T("RETRAINING_NOISE"))'),
            code('v = json.load(open("results/stage12/audits/VERIFICATION.json")); display(pd.DataFrame(v["checks"]))')]


def cells_04():
    f = lambda *n: code("; ".join(f'FIG("{x}")' for x in n))  # noqa: E731
    return [md(U.MARK + "\n---\n# Stage 12 - ablation, sensitivity and error analysis: results"), code(SETUP),
            code('txt = open("results/stage12/STAGE12_FINAL_REPORT_EN.md", encoding="utf-8").read()\ndisplay(Markdown(txt[txt.find("## Status"):txt.find("## Method notation")]))'),
            md("## Ablation"), code('display(T("ABLATION_RESULTS")); display(T("HYPOTHESES"))'), f("Fig12_01_ablation_heldout", "Fig12_01_ablation_validation"),
            md("## Sensitivity (validation)"), code('for w in ("ALPHA", "GAMMA", "BETA"):\n    d = T(f"SENSITIVITY_{w}"); display(d[(d.split == "validation") & (d.seed == "mean")])'),
            f("Fig12_02_sensitivity_alpha_validation", "Fig12_02_sensitivity_gamma_validation", "Fig12_02_sensitivity_beta_validation"),
            md("## Top-2 refinement and oracle"), code('display(T("TOP2_ORACLE_ANALYSIS"))'), f("Fig12_06_transitions_heldout", "Fig12_07_oracle_heldout"),
            md("## Classes, pairs, confusion"), f(*[f"Fig12_03_class_{k}_{d}_heldout" for d in ("Toronto", "Paris") for k in ("IoU", "delta_IoU")], "Fig12_08_pairs_heldout",
                                                  *[f"Fig12_0{k}_{d}_heldout" for d in ("Toronto3D", "ParisLille3D") for k in ("4_confusion", "5_confusion_delta")]),
            code('display(T("PAIR_SEPARABILITY"))')]


if __name__ == "__main__":
    e = U.update("03_UGLNet_Training.ipynb", cells_03(), "03_UGLNet_Training_pre_stage12.ipynb")
    e += U.update("04_UGLNet_Results.ipynb", cells_04(), "04_UGLNet_Results_pre_stage12.ipynb")
    sys.exit(1 if e else 0)
