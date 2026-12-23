"""Build (and optionally execute) the Stage 05 notebooks.

  notebooks/03_UGLNet_Training.ipynb — documents the implemented pipeline by importing the real modules; the only
                                      cell that could train is guarded by RUN_TRAINING = False.
  notebooks/04_UGLNet_Results.ipynb  — reads the Stage 05 artifacts (pending runs are shown as pending) and, in
                                      Supplementary S2, the Stage 05B artifacts (results/ugl_net_stage05b).
Usage: python scripts/build_ugl_net_notebooks.py [--execute]
The previous-work notebooks (01, 02) are not touched.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
KS = {"kernelspec": {"display_name": "Python 3 (lidar-pt24)", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}

SETUP = """import os, sys, json
from pathlib import Path
ROOT = Path(os.environ.get('PROJECT_ROOT', Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, yaml
from IPython.display import Markdown, Image, display
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)
def J(p, default=None):
    try: return json.load(open(p))
    except Exception: return default
"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def training_nb():
    c = [md("""
# 03 — UGL-Net Stage 05 training pipeline (E1 / E2)

This notebook documents the **implemented** Stage 05 pipeline by importing the modules that the detached training
queue uses (`src/ugl_net/*`, `src/models/ugl_net.py`). It does **not** train anything unless `RUN_TRAINING` is set
to `True` explicitly (one guarded cell at the end). Validation split only; held-out scenes are never touched; no
LLM is called.

## 1. Research objective
Uncertainty-guided semantic refinement for urban LiDAR segmentation. Stage 05 asks whether (i) geometric and
semantic context improves a frozen PointNet++ MSG, and (ii) refining only uncertain points is preferable to
unrestricted refinement — producing the strongest *non-LLM* control for a later distillation experiment (E3).

## 2. Experimental design E0–E3
| | Structural | Context | Selective gate | LLM teacher / KD |
|---|---|---|---|---|
| E0 | frozen PointNet++ MSG (multipass_r2) | – | – | – |
| E1 | ✓ (frozen) | ✓ | – (all voxels) | – |
| E2 | ✓ (frozen) | ✓ | ✓ (margin, 2/5/10 %) | – |
| E3 | ✓ | ✓ | ✓ | ✓ (**not in this stage**) |

## 3. Stage 05 scope
12 runs = {E1, E2} × {Toronto-3D, Paris-Lille-3D} × seeds {42, 123, 2027}. The pretrained backbone (seed 42) is
fixed, so seed variation measures the **refinement modules only**.
"""), code(SETUP), md("## 4. Dataset protocol (frozen)"), code("""
from src.datasets.dataset_info import DATASETS, PREPROCESS
display(pd.DataFrame({ds: {'train_pool': v['train_pool'], 'heldout (unused)': v['heldout'], 'classes': v['class_names']}
                      for ds, v in DATASETS.items()}).T)
PREPROCESS
"""), md("## 5. Frozen PointNet++ MSG checkpoints and the 128-D structural feature interface"), code("""
from src.ugl_net import structural_branch as sb
from src.ugl_net.common import BACKBONE_CKPT
import inspect
print(inspect.getsource(sb.FrozenStructuralBranch))
hashes = J('research_logs/ugl_net_stage05/baseline_hashes.json', {})
pd.DataFrame({'checkpoint': {k: str(v) for k, v in BACKBONE_CKPT.items()}, 'sha256 (recorded)': hashes.get('checkpoints', {})})
"""), md("""
## 6–7. Structural feature extraction and caching (multipass_r2)
The cache re-runs the frozen Stage 03 protocol on the **training** and validation splits: greedy coverage blocks of
16,384 voxels, 2 label-independent permutations × 4 disjoint 4,096-point inputs per block, mean of the direct logits
(identical to E0) and mean of the 128-D fp1 features of the same direct predictions. Ranking = `torch.topk` of the
fp32 logits. Because the backbone is frozen, no training-time augmentation is applied (documented protocol choice).
"""), code("""
from src.ugl_net import feature_cache as fc
rows = []
for ds in ['Toronto3D', 'ParisLille3D']:
    for sp in ['train', 'validation']:
        m = J(fc.cache_dir(ds, sp) / 'manifest.json')
        if m: rows.append({'dataset': ds, 'split': sp, 'voxels': sum(m['sizes']), 'complete': m['complete'],
                           'GB': m['disk_bytes'] / 1e9, 'extraction_s': m['extraction_seconds_total'],
                           'min fp16/fp32 head agreement': min(q['head_argmax_agreement_fp16_vs_fp32'] for q in m['quantization_check']),
                           'config_hash': m['inference_config_hash']})
        else: rows.append({'dataset': ds, 'split': sp, 'complete': 'PENDING'})
pd.DataFrame(rows)
"""), code("""
for ds in ['Toronto3D', 'ParisLille3D']:
    e = J(f'outputs/ugl_net/E0_reference/{ds}/metrics.json')
    if e: print(ds, 'E0 from cache: mIoU %.4f OA %.4f | stored Stage 03: %.4f %.4f | prediction mismatches %d' % (
        e['full_resolution']['mIoU'], e['full_resolution']['OA'], e['stage03_stored']['mIoU'], e['stage03_stored']['OA'],
        e['stage03_prediction_consistency']['pred_mismatch']))
"""), md("## 8–9. Geometric and semantic context descriptors (split-restricted, label-free)"), code("""
from src.ugl_net import context_features as cf
print(cf.__doc__)
g, s = cf.feature_names(8, ['Road','Road_marking','Natural','Building','Utility_line','Pole','Car','Fence'])
print(len(g), 'geometric:', g); print(len(s), 'semantic:', s)
"""), md("## 10–12. Context Branch, feature fusion and Top-2 refinement head"), code("""
from src.models.ugl_net import UGLNetRefiner, build_refiner
cfg = yaml.safe_load(open('configs/ugl_net/common.yaml'))
m = build_refiner(8, len(g) + len(s), cfg['model'])
print(m)
print('trainable parameters:', sum(p.numel() for p in m.trainable_parameters()))
"""), md("## 13. Uncertainty gate"), code("""
from src.ugl_net import uncertainty_gate as ug
print(ug.__doc__)
"""), md("## 14–16. E1, E2 and the loss"), code("""
for e in ['E1', 'E2']: print(open(f'configs/ugl_net/{e}.yaml').read())
from src.ugl_net import losses; print(losses.__doc__)
"""), md("## 17–18. Multi-seed configuration, early stopping and the 100 → 200 extension"), code("""
print(open('configs/ugl_net/common.yaml').read())
from src.ugl_net import early_stopping; print(early_stopping.__doc__)
"""), md("## 19. Implementation tests and GPU smoke tests"), code("""
t = J('outputs/ugl_net/tests/test_report.json')
if t: display(pd.DataFrame(t['results'])[['module','test','status','seconds']]); print(t['summary'])
s = J('outputs/ugl_net/smoke/smoke_report.json')
if s:
    print('smoke passed:', s['passed'], '| identical E1/E2 initial state:', s['identical_E1_E2_initial_state'])
    display(pd.DataFrame([{**{'exp': r['experiment'], 'ds': r['dataset'], 'passed': r['passed'],
                              'trainable_params': r['trainable_parameters']}, **r['checks']} for r in s['runs']]))
"""), md("## 20–21. Training queue and checkpoint management"), code("""
from src.ugl_net import run_queue; print(run_queue.__doc__)
reg = J('research_logs/ugl_net_stage05/EXPERIMENT_REGISTRY.json')
if reg: display(pd.DataFrame(reg['runs'])[['name','status','attempts','started','finished']])
"""), md("## 22. Evaluation pipeline"), code("""
from src.ugl_net import evaluation; print(evaluation.__doc__)
"""), md("""
## 23. Reproduction
```bash
source scripts/env_vars.sh
python -m src.ugl_net.feature_cache --dataset Toronto3D      # and ParisLille3D (train + validation)
python -m src.ugl_net.context_features --dataset Toronto3D
python -m src.ugl_net.prepare                               # normalisation, E0 reference, Stage 03 consistency
python -m tests.ugl_net.run_tests && python -m src.ugl_net.smoke
bash scripts/run_ugl_net_stage05.sh start                   # detached 12-run queue (tmux)
bash scripts/status_ugl_net_stage05.sh
```
The guarded cell below runs ONE experiment in-process only if `RUN_TRAINING = True`.
"""), code("""
RUN_TRAINING = False   # explicit guard: opening / re-running this notebook never starts training
if RUN_TRAINING:
    from src.ugl_net.trainer import Run
    Run('E1', 'Toronto3D', 42, 'cuda').execute()
else:
    print('training disabled (RUN_TRAINING = False); the official runs are executed by the detached queue')
""")]
    c += stage0607_training_cells()
    c += stage06d_training_cells()
    c += stage07r_training_cells()
    c += stage07b_training_cells()
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    nb["metadata"] = KS
    return nb


def results_nb():
    c = [md("""
# 04 — UGL-Net Stage 05 results (E0 vs E1 vs E2)

All numbers are read from Stage 05 artifacts (validation split, full resolution unless stated). Runs that have not
finished are shown as **PENDING**; nothing is filled in. E0 is a single fixed checkpoint (no SD).
"""), code(SETUP + "\nR = Path('results/ugl_net_stage05'); T = R / 'tables'; F = R / 'figures'\n"
               "S = J(R / 'EXPERIMENT_SUMMARY.json', {})\n"
               "def tab(n):\n    p = sorted(T.glob(n + '*.csv'))\n    if not p: return 'PENDING (table not generated)'\n    try: return pd.read_csv(p[0])\n    except pd.errors.EmptyDataError: return 'PENDING (no completed runs for this table)'\n"
               "def fig(n):\n    p = sorted(F.glob(n + '*.png'))\n    [display(Image(filename=str(x), width=1000)) for x in p] if p else print('PENDING (figure not generated)')"),
         md("## 1–2. Experiment inventory and completion status"), code("""
reg = J('research_logs/ugl_net_stage05/EXPERIMENT_REGISTRY.json')
display(pd.DataFrame(reg['runs'])[['name','status','attempts','finished']] if reg else 'PENDING')
print('completed runs:', S.get('n_completed', 0), '/ 12')
"""), md("## 3. Training configurations"), code("tab('U01')"),
         md("## 4. Feature-cache statistics"), code("""
rows = []
for ds in ['Toronto3D', 'ParisLille3D']:
    for sp in ['train', 'validation']:
        m = J(f'outputs/ugl_net/feature_cache/{ds}/{sp}/manifest.json')
        if m: rows.append({'dataset': ds, 'split': sp, 'voxels': sum(m['sizes']), 'GB': round(m['disk_bytes']/1e9, 2),
                           'seconds': round(m['extraction_seconds_total'], 1),
                           'voxel error rate': {k: round(v['voxel_error_rate_labelled'], 4) for k, v in m['scene_info'].items()}})
pd.DataFrame(rows)
"""), md("## 5. Context-feature statistics"), code("""
for ds in ['Toronto3D', 'ParisLille3D']:
    s = J(f'outputs/ugl_net/context_cache/{ds}/context_feature_stats.json')
    if s:
        d = pd.DataFrame({'train_mean': s['train']['mean'], 'train_std': s['train']['std'], 'val_mean': s['validation']['mean'],
                          'val_std': s['validation']['std']}, index=s['train']['feature_names'])
        print(ds, 'non-finite replaced:', s['train']['nonfinite_replaced']); display(d.round(3))
"""), md("## 6. Architecture and parameter counts"), code("tab('U10')"),
         md("## 7–8. Learning curves (E1, E2)"), code("fig('UF01'); fig('UF02'); fig('UF03')"),
         md("## 9–10. Early stopping and epoch extension"), code("tab('U11')"),
         md("## 11. Overall segmentation results"), code("display(tab('U02')); display(tab('U03'))"),
         md("## 12. Three-seed reproducibility"), code("fig('UF04'); tab('U12')"),
         md("## 13. Per-class IoU"), code("display(tab('U05')); fig('UF05')"),
         md("## 14. Confusion matrices"), code("fig('UF06')"),
         md("## 15. E0 vs E1 vs E2"), code("tab('U04')"),
         md("## 16. Selection-budget comparison"), code("display(tab('U06')); fig('UF07')"),
         md("## 17. Correction vs harmful correction"), code("display(tab('U07')); fig('UF08')"),
         md("## 18. E1 with the inference gate (diagnostic)"), code("tab('U13')"),
         md("## 19. Uncertainty analysis"), code("""
for ds, D in S.get('datasets', {}).items():
    u = D['E0']['structural_uncertainty']
    print(ds, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in u.items() if k != 'gate'})
    print('  diagnostics:', json.dumps(D.get('diagnostics', {}).get('oracle_top2', {}), indent=None)[:600])
fig('UF09')
"""), md("## 20. Computational efficiency"), code("display(tab('U08')); display(tab('U09')); fig('UF11')"),
         md("## 21. Representative qualitative examples (private — dataset licences restrict redistribution)"),
         code("fig('UF10')"),
         md("## 22–23. Limitations and evidence-based recommendations for E3"), code("""
for n in ['STAGE05_FINAL_REPORT_EN.md', 'E3_RESEARCH_RECOMMENDATIONS.md']:
    p = R / n
    display(Markdown(p.read_text() if p.exists() else f'{n}: PENDING'))
""")]
    c += stage05b_cells()
    c += stage0607_results_cells()
    c += stage06c_results_cells()
    c += stage06d_results_cells()
    c += stage07r_results_cells()
    c += stage07b_results_cells()
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    nb["metadata"] = KS
    return nb


def stage05b_cells():
    """Supplementary S2 (Stage 05B). Reads results/ugl_net_stage05b only; Stage 05 cells above are unchanged."""
    return [
        md("""
---
# Supplementary S2 — Refinement Calibration and LLM Teacher Readiness (Stage 05B)

Post-hoc analysis of the 12 existing Stage 05 checkpoints on cached validation features. **No training, no checkpoint
modification, no held-out inference, no E3, no LLM/API call.** The calibration and diagnostic-assessment subsets are
spatial parts of the validation split that was already used for checkpoint selection, so this is development-data
evidence, not an independent test. Oracle results are THEORETICAL UPPER BOUNDS — NOT ACTUAL LLM PERFORMANCE.
"""),
        code("R2 = Path('results/ugl_net_stage05b'); T2 = R2 / 'tables'; F2 = R2 / 'figures'\n"
             "S2 = J(R2 / 'CALIBRATION_SUMMARY.json', {})\n"
             "def tab2(n):\n    p = sorted(T2.glob(n + '*.csv'))\n    return pd.read_csv(p[0]) if p else 'NOT GENERATED'\n"
             "def fig2(n):\n    p = sorted(F2.glob(n + '*.png'))\n    [display(Image(filename=str(x), width=1000)) for x in p] if p else print('NOT GENERATED')\n"
             "def sec2(f, h):\n    t = (R2 / f).read_text() if (R2 / f).exists() else ''\n    i = t.find(h)\n    display(Markdown(t[i:] if i >= 0 else t))\n"
             "print('Stage 05B status:', S2.get('status')); print(json.dumps(S2.get('checks', {}), indent=1))"),
        md("## S2.1 Scientific motivation\nStage 05 showed that E2 improves mIoU but, on Toronto-3D, lowers OA and "
           "corrupts more points than it corrects. Stage 05B asks whether a pre-declared, label-free change of the "
           "operating point (SWITCH threshold, gate budget) removes this trade-off without retraining, and prepares a "
           "fair non-LLM control and local teacher-candidate manifests for a future E3."),
        md("## S2.2 Data partitioning"), code("display(tab2('C02')); tab2('C01')"),
        md("## S2.3 Threshold analysis"), code("fig2('BF01'); fig2('BF02'); fig2('BF03')"),
        md("## S2.4 Budget analysis"), code("display(tab2('C03_threshold_budget_grid').head(60)); fig2('BF05'); fig2('BF14')"),
        md("## S2.5 Three-seed comparisons"), code("display(tab2('C04')); fig2('BF06')"),
        md("## S2.6 Selected operating point"), code("display(tab2('C05')); print(json.dumps(J(R2 / 'SELECTED_E2_PROTOCOL.json', {}).get('datasets', {}), indent=1)[:3000])"),
        md("## S2.7 Diagnostic assessment"), code("t = tab2('C06'); display(t[t.subset == 'assessment'] if hasattr(t, 'subset') else t); tab2('C07')"),
        md("## S2.8 OA–mIoU trade-off"), code("fig2('BF04')"),
        md("## S2.9 Class-pair diagnostics"), code("display(tab2('C09')); fig2('BF08')"),
        md("## S2.10 Probability-only control"), code("display(tab2('C11_')); display(tab2('C11b')); fig2('BF10')"),
        md("## S2.11 Road_marking analysis"), code("display(tab2('C10')); fig2('BF09'); display(tab2('C08'))"),
        md("## S2.12 Remaining oracle headroom — THEORETICAL UPPER BOUND, NOT ACTUAL LLM PERFORMANCE"),
        code("display(tab2('C12')); fig2('BF11')"),
        md("## S2.13 Distribution shift (training-cache predictions are IN-SAMPLE)"),
        code("display(tab2('C13_')); display(tab2('C13b')); fig2('BF12')"),
        md("## S2.14 Teacher sample preparation (local manifests only; nothing was sent)"),
        code("display(tab2('C14')); fig2('BF13'); sec2('GEMINI_TEACHER_READINESS.md', '## Payload schema')"),
        md("## S2.15 Recommended E3 protocol"), code("display(tab2('C15')); sec2('E3_MATCHED_COMPARISON_PROTOCOL.md', '## Two comparisons')"),
        md("## S2.16 Remaining limitations and answers"), code("sec2('STAGE05B_FINAL_REPORT_EN.md', '## Answers')"),
    ]


def stage0607_training_cells():
    """Stage 06/07 (GPT teacher + E3 / E2-Smooth). Documentation only: no API call and no training from this notebook."""
    return [
        md("""
---
# Stage 06 / 07 — GPT-6.1 Terra offline teacher, E3 distillation and the E2-Smooth control

**This notebook never calls the OpenAI API, never reads a credential and never trains.** Paid teacher requests run
only inside the detached controller (`python -m src.ugl_net.stage06_07`), and only for a dataset whose external
processing is authorised in `configs/ugl_net/teacher_authorization.yaml` (written by the user), from a private
execution context, with `UGL_ALLOW_PAID_API=1`. GPT is an offline teacher; it is not part of the deployed network.
"""),
        md("""## Teacher architecture
`payload.py` (strict label-free allowlist) -> `prompts.py` (frozen instruction, class definitions) -> Responses API
(`store=false`, strict Structured Outputs `schema.py`, Batch API) -> `response_validation.py` -> `teacher_cache.py`
(local join with training ground truth; only VALID, non-abstained, GT-in-Top-2, teacher = GT candidate are accepted)
-> `training_targets.npz` -> `distillation_trainer.py`. Every request is reserved in the crash-safe ledger
(`budget.py`) before the network call."""),
        code("import yaml\nT = yaml.safe_load(open('configs/ugl_net/teacher_openai.yaml'))\n"
             "print({k: T[k] for k in ('provider', 'model', 'endpoint', 'store', 'reasoning_effort', 'max_output_tokens')})\n"
             "print('budget:', T['budget']); print('pricing:', T['pricing']['standard'], T['pricing']['batch'])\n"
             "print('acceptance rule (pre-declared):', T['acceptance'])\n"
             "print('authorization record:', yaml.safe_load(open('configs/ugl_net/teacher_authorization.yaml')))"),
        md("## Teacher payload (allowlist) and output schema — SYNTHETIC example values"),
        code("from src.ugl_net.llm_teacher import payload as P, schema as S, prompts as PR\n"
             "print(json.dumps(P.ALLOWLIST, indent=1, default=str)[:2500])\nprint(json.dumps(S.SCHEMA, indent=1))\n"
             "print(PR.instructions('Toronto-3D'))"),
        md("""## Distillation loss and the E2-Smooth control
`L_E3 = L_E2 (historical weighted BCE, unchanged) + 0.30 * mean_hits BCEWithLogits(z, q_teacher)`; empty KD batches give
an exact zero. `E2-Smooth` uses the same hits, weight and normalisation with `q` = mean teacher score of the same
(dataset, binary GT target, directed pair) (fallback: dataset, target). Teacher targets are attached only to points
the historical E2 sample stream draws anyway; budget = 50 epochs = 25,000 updates, as every historical E2 run."""),
        code("from src.ugl_net.common import load_cfg\n"
             "for e in ('E2', 'E3', 'E2_Smooth'):\n    c = load_cfg(e, 'Toronto3D', 42)\n"
             "    print(e, c.get('distillation', {}).get('weight'), c['training']['min_epochs'], c['training']['absolute_max_epochs'], c['model'] == load_cfg('E2', 'Toronto3D', 42)['model'])"),
        md("""## Execution and reproduction
```bash
bash scripts/run_ugl_net_stage06_07.sh start          # detached controller (tmux <TMUX_SESSION>)
bash scripts/status_ugl_net_stage06_07.sh             # status, heartbeat, budget, runs
python -m src.ugl_net.stage06_07 --mock-dry-run       # S06-S11 with a SYNTHETIC mock client (no network, no cost)
python -m src.ugl_net.distillation_smoke --dataset Toronto3D   # GPU smoke (SYNTHETIC cache)
python -m src.ugl_net.distillation_trainer --exp E3 --dataset Toronto3D --seed 42   # one run (needs a real cache)
```"""),
        code("p = Path('research_logs/ugl_net_stage06_07/EXECUTION_STATUS.json')\n"
             "s = json.loads(p.read_text()) if p.exists() else {}\nprint(s.get('status')); print(json.dumps(s.get('datasets', {}), indent=1))"),
    ]


def stage0607_results_cells():
    """Supplementary S3 (Stage 06/07). Reads results/ugl_net_stage06 and results/ugl_net_stage07 only."""
    return [
        md("""
---
# Supplementary S3 — Stage 06/07: GPT teacher, E3 and the E2-Smooth control

Only executed results are shown. Parts that were not executed are reported as such, with their blocking reason.
"""),
        code("R6, R7 = Path('results/ugl_net_stage06'), Path('results/ugl_net_stage07')\n"
             "for p in (R6 / 'STAGE06_STATUS.json', R7 / 'STAGE07_STATUS.json'):\n"
             "    print(p.name, json.dumps(J(p, {}), indent=1)[:1500])"),
        md("## S3.1 Authorization and API readiness"),
        code("display(Markdown((R6 / 'AUTHORIZATION_STATUS.md').read_text()))"),
        md("## S3.2 Teacher pilot (frozen configuration), acceptance, cache, cost"),
        code("def T(root, n):\n    p = root / 'tables' / f'{n}.csv'\n    return pd.read_csv(p) if p.exists() and p.stat().st_size > 2 else f'{n}: not generated (no rows)'\n"
             "for n in ('T6_01_readiness', 'T6_03_pilot_response_quality', 'T6_02_pilot_teacher_vs_baselines', 'T6_04_acceptance',\n"
             "          'T6_05_pilot_pairs', 'T6_06_teacher_cache', 'T6_07_api_cost'):\n    print(n); display(T(R6, n))"),
        md("## S3.3 E3 / E2-Smooth student equivalence and smoke tests"),
        code("display(T(R7, 'T7_01_student_equivalence_smoke'))"),
        md("## S3.4 Validation comparison (E0, E1, E2, E2-Smooth, E3)"),
        code("for n in ('T7_02_validation_full', 'T7_03_paired_seed_differences', 'S7_teacher_target_coverage', 'S7_efficiency'):\n"
             "    print(n); display(T(R7, n))\n"
             "f = R7 / 'figures' / 'F7_01_validation_mIoU_primary.png'\nif f.exists(): display(Image(str(f)))\n"
             "print(json.dumps(J(R7 / 'STAGE07_STATUS.json', {}).get('verdict'), indent=1))\n"
             "display(Markdown((R7 / 'FINAL_EVALUATION_READINESS.md').read_text()))"),
        md("## S3.5 Limitations"),
        code("display(Markdown((R7 / 'STAGE07_FINAL_REPORT_EN.md').read_text().split('## Stage 08')[-1]))"),
    ]


def stage06c_results_cells():
    """Supplementary S3C (Stage 06C). Reads results/ugl_net_stage06c only (exploratory reuse of the Stage 06 pilot)."""
    def tbls(*names):
        return ("for n in (" + ", ".join(repr(n) for n in names) + ",):\n    print(n); display(T(R6C, n))")

    def figs(*names):
        return ("for n in (" + ", ".join(repr(n) for n in names) + ",):\n"
                "    f = R6C / 'figures' / f'{n}.png'\n    display(Image(str(f))) if f.exists() else print(n, 'not generated')")
    return [
        md("""
---
# Supplementary S3 — Teacher Complementarity and Distillation Feasibility (Stage 06C, labelled S3C)

**Exploratory, post-hoc** reuse of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision
(teacher REJECTED on both datasets) is unchanged. No API call, no training, no held-out data; additional cost USD 0.
Oracle results are ground-truth upper bounds, **not deployable performance**. No E3 result is shown because none exists.
"""),
        code("R6C = Path('results/ugl_net_stage06c')\nS6C = J(R6C / 'STAGE06C_SUMMARY.json', {})\n"
             "print('status:', S6C.get('stage_status'), '| recommendation:', S6C.get('recommendation', {}).get('recommendation'))\n"
             "print('responses:', S6C.get('responses_analysed'), '| integrity:', S6C.get('integrity'))"),
        md("## S3C.1 Historical failed-pilot reference (reproduced, unchanged)"), code(tbls("P01_historical_pilot_reproduction")),
        md("## S3C.2 Complementarity analysis (A–F; E2 evaluated in-sample)"),
        code(tbls("P02_complementarity_matrix") + "\n" + figs("F01_teacher_E2_agreement", "F02_complementary_vs_harmful")),
        md("## S3C.3 Matched-subset comparison and the in-sample bias of E2"),
        code(tbls("P03_matched_subsets", "P03b_E2_in_sample_vs_out_of_sample") + "\n" + figs("F03_matched_subset_accuracy")),
        md("## S3C.4 Hybrid diagnostics (exploratory; thresholds not validated)"),
        code(tbls("P04_hybrid_E2_fallback", "P05_teacher_strength_policies") + "\n" + figs("F04_hybrid_coverage_accuracy")),
        md("## S3C.5 Complementarity oracle — GROUND-TRUTH ORACLE, NOT DEPLOYABLE PERFORMANCE"),
        code(tbls("P06_complementarity_oracle") + "\n" + figs("F05_oracle_headroom")),
        md("## S3C.6 Candidate-pair analysis and Road_marking"),
        code(tbls("P07_class_pairs", "P08_road_marking") + "\n" + figs("F06_pair_complementarity", "F06b_pair_complementarity_heatmap")),
        md("## S3C.7 Soft-score quality (self-reported scores; nothing fitted)"),
        code(tbls("P09_teacher_score_distribution", "P09b_score_within_group", "P10_teacher_vs_E2_scores") + "\n" +
             figs("F07_teacher_score_distribution", "F08_teacher_vs_E2_score")),
        md("## S3C.8 Semantic evidence codes (tags, not verified attributes)"),
        code(tbls("P11_evidence_frequency", "P11b_evidence_informativeness", "P11c_evidence_combinations") + "\n" +
             figs("F09_evidence_codes_by_outcome")),
        md("## S3C.9 Teacher supervision eligibility and density"),
        code(tbls("P12_eligibility_simulation", "P13_supervision_density") + "\n" + figs("F10_supervision_density")),
        md("## S3C.10 Cost analysis"),
        code(tbls("P14_budget_scenarios", "P14b_unit_costs", "P14c_historical_usage_by_phase") + "\n" + figs("F11_cost_per_useful_target")),
        md("## S3C.11 Proposed fresh pilot (not authorised, nothing sent)"),
        code(tbls("P16_fresh_pilot_protocol") + "\ndisplay(Markdown((R6C / 'FRESH_PILOT_PROTOCOL.md').read_text()))"),
        md("## S3C.12 Recommended E3 design"),
        code(tbls("P15_design_decision_matrix") + "\ndisplay(Markdown((R6C / 'E3_DESIGN_RECOMMENDATION.md').read_text()))"),
        md("## S3C.13 Scientific limitations"),
        code("display(Markdown((R6C / 'STAGE06C_FINAL_REPORT_EN.md').read_text().split('## Limitations')[-1]))"),
    ]


def stage06d_training_cells():
    """Stage 06D additions to notebook 03: spatially restricted E2-CrossFit training (documentation; no training)."""
    return [
        md("""
---
# Stage 06D — spatially restricted E2-CrossFit training

Two refinement heads (`E2-CrossFit_Toronto3D_seed42`, `E2-CrossFit_ParisLille3D_seed42`) trained with the **unchanged**
historical trainer (`src/ugl_net/trainer.py`) through `src/ugl_net/crossfit_trainer.py`, which substitutes, inside the
run only: (1) the training pool = original scene-wise 10 % uncertainty gate (ranked over the FULL training split, labelled)
minus 40 m pilot tiles and their 5 m buffer; (2) class weights recomputed with the `preprocess.py` formula over permitted
labelled voxels; (3) feature normalisation refitted on the permitted region. Validation, checkpoint selection (validation
mIoU, 5 % budget), seed-42 initialisation, architecture, loss and optimizer are the historical ones. Budget matched to
historical E2 seed42: 50 epochs = 25,000 updates, no extension. The frozen PointNet++ backbone saw the pilot tiles during
its own training: the later pilot is **refinement-head-out-of-sample** only.
"""),
        md("## Label-isolation design and audit"), code("""
leak = J('research_logs/ugl_net_stage06d/LEAKAGE_AUDIT.json', {})
print('audit passed:', leak.get('passed'))
for ds, a in (leak.get('per_dataset') or {}).items():
    print(ds, a['violations'], '| sampler draws replayed:', a['sampler_replay']['draws'],
          '| min distance primary -> supervised (m):', round(a['min_linf_distance_primary_to_supervised_m'], 2))
"""),
        md("## Reproduction configuration"), code("""
print(open('configs/ugl_net/E2_CrossFit.yaml').read())
print(open('configs/ugl_net/stage06d.yaml').read())
for ds in ['Toronto3D', 'ParisLille3D']:
    m = J(f'outputs/ugl_net/E2_CrossFit/{ds}/seed42/initialization_manifest.json')
    if m: print(ds, 'trainable parameters', m['trainable_parameters'], '| pool', m['train_pool_stats']['pool_voxels'],
                '| init sha', m['initial_trainable_state_sha256'][:16])
print('python -m src.ugl_net.crossfit_trainer --dataset Toronto3D   # (and ParisLille3D); --smoke for the smoke test')
"""),
        md("## Training results"), code("""
q = J('research_logs/ugl_net_stage06d/CROSSFIT_QUALITY.json', {})
display(pd.DataFrame([{'dataset': ds, 'epochs': v['epochs'], 'updates': v['updates'], 'best_epoch': v['best_epoch'],
                       'hist_E2_mIoU': v['historical_mIoU'], 'CrossFit_mIoU': v['crossfit_mIoU'], 'drop_pp': v['drop_pp'],
                       'quality_check': v['passed']} for ds, v in q.items()]))
f = Path('results/ugl_net_stage06d/figures/F02_crossfit_learning_curves.png')
display(Image(str(f))) if f.exists() else print('figure not generated')
""")]


def stage06d_results_cells():
    """Supplementary S4 (Stage 06D). Reads results/ugl_net_stage06d only; never calls the API."""
    def tbls(*names):
        return ("for n in (" + ", ".join(repr(n) for n in names) + ",):\n    print(n); display(T4(n))")

    def figs(*names):
        return ("for n in (" + ", ".join(repr(n) for n in names) + ",):\n"
                "    f = R6D / 'figures' / f'{n}.png'\n    display(Image(str(f))) if f.exists() else print(n, 'not generated')")
    return [
        md("""
---
# Supplementary S4 — Final Spatially Disjoint Teacher Pilot (Stage 06D)

New primary pilot of 120 anchors per dataset drawn (label-free) from 40 m pilot tiles inside the original training split
that were excluded, with a 5 m buffer, from the training of the **E2-CrossFit** refinement heads. Teacher unchanged
(gpt-6.1-terra, reasoning low, frozen Stage 06 prompt/schema/payload, Batch API). **Refinement-head-out-of-sample
evaluation**: the frozen backbone was trained on the whole training split. E2-Historical is an in-sample diagnostic.
Executing this notebook makes no API request.
"""),
        code("R6D = Path('results/ugl_net_stage06d')\nS6D = J(R6D / 'STAGE06D_SUMMARY.json', {})\n"
             "def T4(n):\n    p = R6D / 'tables' / f'{n}.csv'\n    if not p.exists(): return f'{n}: not generated'\n"
             "    try: return pd.read_csv(p)\n    except pd.errors.EmptyDataError: return f'{n}: empty'\n"
             "print('final status:', S6D.get('final_status'), '| outcome:', S6D.get('outcome'), '| verdicts:', S6D.get('verdicts'))\n"
             "print('frozen protocol sha256:', S6D.get('protocol_sha256'))"),
        md("## S4.1 Stage 06C numerical reconciliation"), code(tbls("T01_historical_metric_reconciliation")),
        md("## S4.2 Spatial partition (aggregate only; no geometry rendered)"),
        code(tbls("T02_spatial_partition", "T06_pilot_population") + "\n" + figs("F01_spatial_partition")),
        md("## S4.3 E2-CrossFit training results"),
        code(tbls("T04_crossfit_training", "T05_validation_hist_vs_crossfit") + "\n" +
             figs("F02_crossfit_learning_curves", "F03_hist_vs_crossfit_validation")),
        md("## S4.4 Leakage audit"), code(tbls("T03_label_isolation_audit")),
        md("## S4.5 New GPT pilot"), code(tbls("T07_validity_abstention", "T08_matched_accuracy") + "\n" +
                                          figs("F06_teacher_abstention", "F04_matched_pilot_accuracy")),
        md("## S4.6 Matched complementarity comparison"),
        code(tbls("T09_complementarity_matrix", "T10_overrides", "T13_pair_diversity", "T12_confidence_intervals") + "\n" +
             figs("F05_B_vs_C", "F07_pair_complementarity")),
        md("## S4.7 Non-LLM control"), code(tbls("T11_non_llm_control")),
        md("## S4.8 Acceptance decisions"), code(tbls("T14_acceptance", "T16_final_decision")),
        md("## S4.9 API cost"), code(tbls("T15_api_cost") + "\n" + figs("F08_cost_and_yield")),
        md("## S4.10 Final recommendation"),
        code("display(Markdown((R6D / 'FINAL_RESEARCH_RECOMMENDATION.md').read_text()))"),
    ]


def stage07r_training_cells():
    """Stage 07 Revised additions to notebook 03 (documentation + guarded reproduction; no API, no training by default)."""
    return [
        md("""
---
# Revised Method — Class-Pair-Aware Semantic Prior Modulation (LG-CPAR, Stage 07 Revised)

**Motivation.** E2 improves mIoU over the frozen backbone but makes harmful switches (notably on Toronto-3D); different
Top-2 candidate pairs depend on different geometric cues, and some pairs are hard to separate from XYZ alone. The Stage
06-06D per-voxel GPT teacher was rejected. The revised role of the LLM is therefore *offline, generic class-pair knowledge*:
for every unordered class pair it rates how useful each of 10 interpretable feature groups is (0-4), from class names and
generic definitions only — never from samples, labels, statistics or results.

**Mechanism.** For a voxel with ordered candidates (top1, top2): `a = MLP([emb1(top1) || emb2(top2)])` (zero-initialised
output), `log w_g = 0.35 (tanh(a_g) - mean_g tanh(a)) + 0.30 P[top1, top2, g]`, and every z-scored context column of group
g is multiplied by `w_g` before the unchanged E2 context branch (6 confidence controls stay unmodulated). `P` is a frozen,
symmetric C x C x 10 buffer. **Variants** differ only in `P`: E3-CPAR (zeros), E4-Rule (deterministic rule-based control
with no dedicated LLM-generated pair-prior responses, written by the AI agent), E4-LG-CPAR (GPT-6.1 Terra ratings).
**Prior normalisation:** `v = (r - 2)/2; v -= mean(v); p = v / max(1, max|v|)`.
"""),
        md("## Feature-group mapping"), code("""
for ds in ['Toronto3D', 'ParisLille3D']:
    s = J(f'outputs/ugl_net/cpar_knowledge/manifests/feature_groups_{ds}.json')
    if not s: print(ds, 'schema not frozen yet'); continue
    display(pd.DataFrame([{'group': g['id'], 'source': g['source'], 'n_columns': len(g['columns']),
                           'columns': ', '.join(g['column_names'])} for g in s['groups']]
                         + [{'group': 'unmodulated', 'source': 'prediction', 'n_columns': len(s['unmodulated']['columns']),
                             'columns': ', '.join(s['unmodulated']['column_names'])}]))
"""),
        md("## Rule prior construction"), code("""
print(open('configs/ugl_net/rule_prior.yaml').read()[:3000])
"""),
        md("""## GPT semantic Knowledge Bank generation
Batch API, `store=false`, strict JSON schema, frozen prompts (`src/ugl_net/cpar/semantic_prompts.py`). Procedure:
generation -> one retry for schema failures -> review -> one regeneration for MAJOR_CONTRADICTION -> neutral fallback.
The bank is frozen (hash + private commit) before E4-LG training. **The cell below never calls the API** unless
`RUN_PAID_GENERATION` is set *and* the controller's paid gate passes; it is executed by the detached controller only."""),
        code("""
RUN_PAID_GENERATION = False   # paid; executed only by src.ugl_net.stage07_revised (S05-S09)
st = J('research_logs/ugl_net_stage07_revised/KNOWLEDGE_BANK_STATUS.json', {})
print('knowledge bank status:', json.dumps(st.get('resolution', {}).get('total', 'not generated')))
if RUN_PAID_GENERATION:
    raise SystemExit('use: bash scripts/run_ugl_net_stage07_revised.sh start  (the controller enforces budget gates)')
"""),
        md("## Matched training configuration and reproduction"), code("""
for n in ['E3_CPAR', 'E4_Rule', 'E4_LG_CPAR']:
    print(open(f'configs/ugl_net/{n}.yaml').read())
RUN_TRAINING = False
if RUN_TRAINING:
    import subprocess, sys
    subprocess.run([sys.executable, '-m', 'src.ugl_net.cpar.trainer', '--exp', 'E3_CPAR', '--dataset', 'Toronto3D', '--seed', '42'])
else:
    print('python -m src.ugl_net.cpar.trainer --exp E3_CPAR --dataset Toronto3D --seed 42 [--smoke]   # official runs: controller S13')
a = J('research_logs/ugl_net_stage07_revised/S10_architecture.json', {})
print('architecture verification passed:', a.get('passed'), '| trainable params:', a.get('trainable_parameters'),
      '| E2:', a.get('e2_trainable_parameters'), '| identity max |dz|:', a.get('identity_max_abs_diff'))
""")]


def stage07r_results_cells():
    """Supplementary S5 (Stage 07 Revised). Reads results/ugl_net_stage07_revised only; never calls the API."""
    def tbls(*names):
        return ("for n in (" + ", ".join(repr(n) for n in names) + ",):\n    print(n); display(T5(n))")

    def figs(*names):
        return ("for n in (" + ", ".join(repr(n) for n in names) + ",):\n"
                "    f = R7R / 'figures' / f'{n}.png'\n    display(Image(str(f), width=1000)) if f.exists() else print(n, 'not generated')")
    return [
        md("""
---
# Supplementary S5 — LG-CPAR Revised Method (Stage 07 Revised)

**Historical LLM-teacher rejection.** Stages 06-06D tested GPT-6.1 Terra as a per-voxel teacher; it was rejected on both
datasets (insufficient complementary corrections, final spatially disjoint pilot outcome C). **Revised LLM role:** a
one-off generic class-pair prior (64 unordered pairs), evaluated only through matched comparisons against a neutral prior
(E3-CPAR) and a deterministic rule prior (E4-Rule). Validation split only; no held-out evaluation. Executing this
notebook makes no API request.
"""),
        code("R7R = Path('results/ugl_net_stage07_revised')\nS7R = J(R7R / 'STAGE07_REVISED_SUMMARY.json', {})\n"
             "def T5(n):\n    p = R7R / 'tables' / f'{n}.csv'\n    if not p.exists(): return f'{n}: not generated'\n"
             "    try: return pd.read_csv(p)\n    except pd.errors.EmptyDataError: return f'{n}: empty'\n"
             "print('final status:', S7R.get('final_status'), '| outcome:', S7R.get('outcome'), S7R.get('outcome_label'),"
             " '| selected:', S7R.get('selected_method'))\nprint('frozen protocol sha256:', S7R.get('protocol_sha256'))"),
        md("## S5.1 Architecture and parameters"), code(tbls("T01_architecture_comparison", "T02_parameter_counts", "T03_feature_groups")
                                                      + "\n" + figs("F01_lgcpar_architecture", "F02_modulation_mechanism")),
        md("## S5.2 Knowledge Bank analysis"), code(tbls("T04_prior_bank_summary", "T05_llm_bank_coverage_quality", "T06_rule_gpt_agreement")
                                                  + "\n" + figs("F03_prior_bank_comparison", "F04_pair_prior_heatmaps", "F05_rule_gpt_agreement")),
        md("## S5.3 Training inventory"), code(tbls("T08_training_inventory") + "\n" + figs("F07_training_curves")),
        md("## S5.4 Validation results and multi-seed comparison"),
        code(tbls("T09_main_validation_comparison", "T10_per_seed_results", "T11_mean_and_sample_sd", "T12_paired_differences",
                  "T17_fixed_operating_points") + "\n" + figs("F08_multiseed_miou", "F09_oa_miou_tradeoff")),
        md("## S5.5 Per-class IoU and Toronto diagnostics"), code(tbls("T13_per_class_iou", "T14_toronto_seven_class") + "\n" +
                                                                  figs("F10_per_class_iou_delta")),
        md("## S5.6 Error-correction analysis"), code(tbls("T15_candidate_pair_corrections", "T16_beneficial_harmful_switches") + "\n" +
                                                      figs("F11_beneficial_harmful", "F12_candidate_pair_performance")),
        md("## S5.7 Effective modulation"), code(tbls("T18_modulation_statistics") + "\n" + figs("F06_effective_modulation")),
        md("## S5.8 Prior interventions (inference only)"), code(tbls("T19_prior_interventions") + "\n" + figs("F13_prior_intervention")),
        md("## S5.9 Computational efficiency"), code(tbls("T20_computational_efficiency") + "\n" + figs("F14_parameters_latency")),
        md("## S5.10 API expenditure"), code(tbls("T07_api_expenditure") + "\n" + figs("F15_api_expenditure")),
        md("## S5.11 Scientific conclusions and limitations"),
        code(tbls("T21_decision_matrix") + "\nfor i, a in (S7R.get('answers') or {}).items():\n    print(f'Q{i}.', a)\n"
             "p = R7R / 'FINAL_MODEL_RECOMMENDATION.md'\ndisplay(Markdown(p.read_text())) if p.exists() else print('not generated')"),
    ]


def stage07b_training_cells():
    """Stage 07B additions to notebook 03 (documentation + guarded reproduction; no API, no training by default)."""
    return [
        md("""
---
# Dynamic LG-CPAR — Sample-Adaptive Semantic Modulation (Stage 07B)

**Motivation.** Static CPAR (Stage 07 Revised) applies one weight vector per ordered candidate pair, so two voxels with
the same Top-2 pair always receive the same modulation. Dynamic CPAR makes the modulation depend on the voxel: the
conditioning `u = [z-scored context x | e1(top1) | e2(top2)]` feeds an encoder `(D+32) -> 64 -> 32` (SiLU), a
modulation head `a(u)` (zero-initialised) and a gate `g(u) = sigmoid(.)` (initial value 0.5):

`log w = 0.35 * centre(g * tanh a) + 0.30 * centre(g * P[top1, top2])`, `w = exp(log w)`; protected confidence
columns keep weight 1. `P` is the frozen Stage 07R prior (no new knowledge, no API). **Variants** differ only in `P`:
E5-Dynamic (neutral), E6-Dynamic-Rule (rule), E6-Dynamic-LG (GPT). At initialisation E5 reproduces E2 exactly; the gate
at 0.5 halves the initial prior strength relative to static CPAR. Training uses the historical E2 adaptive protocol
(min 50, max 100, extension to 200 under the frozen criteria); Table A uses the best checkpoint within 50 epochs.
Dynamic vs static differs in both sample adaptation and capacity (~9k extra parameters); the two are not isolated.
"""),
        md("## Configuration, verification and reproduction"), code("""
for n in ['E5_Dynamic', 'E6_Dynamic_Rule', 'E6_Dynamic_LG', 'stage07b']:
    print(open(f'configs/ugl_net/{n}.yaml').read())
a = J('research_logs/ugl_net_stage07b/S02_architecture.json', {})
print('architecture verification passed:', a.get('passed'), '| identity max |dz|:', a.get('identity_max_abs_diff'))
for ds, v in (a.get('per_dataset') or {}).items():
    print(ds, 'trainable', v['dynamic_trainable_parameters'], 'vs E2', v['e2_trainable_parameters'], f"(+{v['overhead_vs_E2']})")
RUN_TRAINING = False
if RUN_TRAINING:
    import subprocess, sys
    subprocess.run([sys.executable, '-m', 'src.ugl_net.cpar.dynamic_trainer', '--exp', 'E5_Dynamic', '--dataset', 'Toronto3D', '--seed', '42'])
else:
    print('python -m src.ugl_net.cpar.dynamic_trainer --exp E5_Dynamic --dataset Toronto3D --seed 42 [--smoke]   # official runs: controller S06')
""")]


def stage07b_results_cells():
    """Supplementary S6 (Stage 07B). Reads results/ugl_net_stage07b only; never calls the API."""
    def tbls(*names):
        return ("for n in (" + ", ".join(repr(n) for n in names) + ",):\n    print(n); display(T6(n))")

    def figs(*names):
        return ("for n in (" + ", ".join(repr(n) for n in names) + ",):\n"
                "    f = R7B / 'figures' / f'{n}.png'\n    display(Image(str(f), width=1000)) if f.exists() else print(n, 'not generated')")
    return [
        md("""
---
# Supplementary S6 — Dynamic LG-CPAR (Stage 07B)

Sample-adaptive extension of the class-pair-aware refinement, evaluated with the frozen Stage 07R priors (neutral,
rule, GPT) and the historical E2 adaptive training protocol. Validation split only; no held-out evaluation; executing
this notebook makes no API request (Stage 07B API spend USD 0.00).
"""),
        code("R7B = Path('results/ugl_net_stage07b')\nS7B = J(R7B / 'STAGE07B_SUMMARY.json', {})\n"
             "def T6(n):\n    p = R7B / 'tables' / f'{n}.csv'\n    if not p.exists(): return f'{n}: not generated'\n"
             "    try: return pd.read_csv(p)\n    except pd.errors.EmptyDataError: return f'{n}: empty'\n"
             "print('final status:', S7B.get('final_status'), '| outcome:', S7B.get('outcome'), S7B.get('outcome_label'),"
             " '| selected:', S7B.get('selected_method'))\nprint('frozen protocol sha256:', S7B.get('protocol_sha256'))"),
        md("## S6.1 Architecture and parameters"), code(tbls("T01_architecture_comparison", "T02_parameter_counts") + "\n" +
                                                      figs("F01_dynamic_architecture")),
        md("## S6.2 Adaptive training"), code(tbls("T03_adaptive_training_summary", "T09_common_budget_comparison") + "\n" +
                                            figs("F02_training_curves")),
        md("## S6.3 Matched validation comparison (Table A primary, Table B adaptive)"),
        code(tbls("T04_tableA_matched_50_epochs", "T05_tableB_adaptive", "T06_per_seed_results", "T15_secondary_operating_points")
             + "\n" + figs("F03_multiseed_tableA", "F04_tableA_vs_tableB")),
        md("## S6.4 Scientific comparisons A-E"), code(tbls("T07_comparisons_tableA", "T08_comparisons_tableB") + "\n" +
                                                     figs("F05_comparisons_forest")),
        md("## S6.5 Class and candidate-pair errors"),
        code(tbls("T10_per_class_iou", "T11_per_class_precision_recall", "T12_corrections", "T13_candidate_pair_corrections",
                  "T14_toronto_7class_road_marking") + "\n" + figs("F06_per_class_delta_iou", "F07_net_corrected_points")),
        md("## S6.6 Dynamic modulation behaviour (descriptive, not causal)"),
        code(tbls("T16_dynamic_modulation_statistics", "T17_gate_relationships") + "\n" +
             figs("F08_gate_distribution", "F09_within_vs_between_pair", "F10_learned_vs_prior_magnitude", "F11_gate_relationships")),
        md("## S6.7 Prior interventions (inference only)"), code(tbls("T18_prior_interventions") + "\n" + figs("F12_prior_interventions")),
        md("## S6.8 Computational efficiency"), code(tbls("T19_computational_efficiency") + "\n" + figs("F13_efficiency")),
        md("## S6.9 Decision and recommendation"),
        code(tbls("T20_decision_matrix") + "\np = R7B / 'FINAL_METHOD_RECOMMENDATION.md'\n"
             "display(Markdown(p.read_text())) if p.exists() else print('not generated')"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="notebook file names to (re)build, e.g. 04_UGLNet_Results.ipynb")
    a = ap.parse_args()
    NB.mkdir(exist_ok=True)
    out = {"03_UGLNet_Training.ipynb": training_nb, "04_UGLNet_Results.ipynb": results_nb}
    out = {k: v() for k, v in out.items() if not a.only or k in a.only}
    for n, nb in out.items():
        nbf.write(nb, NB / n)
        print("wrote", NB / n)
    if a.execute:
        rc = 0
        for n in out:
            r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                "--ExecutePreprocessor.timeout=1800", "--ExecutePreprocessor.kernel_name=python3",
                                str(NB / n)], cwd=ROOT / "notebooks")
            print(n, "executed rc", r.returncode)
            rc |= r.returncode
        sys.exit(rc)


if __name__ == "__main__":
    main()
