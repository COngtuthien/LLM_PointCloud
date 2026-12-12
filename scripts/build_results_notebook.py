"""Build notebooks/02_Previous_Work_Results.ipynb (the main scientific analysis notebook).

Every code cell reads real artifacts: lightweight summaries under results/ (synchronised to Windows) and,
when the remote datasets/predictions are present, the raw prediction arrays (cells marked REMOTE-ONLY).
Execute with:  jupyter nbconvert --to notebook --execute --inplace notebooks/02_Previous_Work_Results.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# Previous-Work Results: Verified Baseline Analysis for Uncertainty-Guided Semantic Reasoning

**Scope.** Verification and analysis of eight baseline experiments (4 models × 2 datasets, seed 42) for urban
LiDAR semantic segmentation (Toronto-3D, Paris-Lille-3D), and an empirical study of prediction ambiguity,
uncertainty and the *theoretical* potential of selective semantic disambiguation.

**Conventions used throughout**
* *Validation* = local, spatially separated validation windows (model-selection split). All research-development
  analyses (top-k, uncertainty, calibration, thresholds, oracle, structure) use validation data **only**.
* *Held-out* = Toronto-3D L002 and Paris-Lille-3D Lille2, reported in separate tables, **never** used for decisions;
  they are local evaluations, not official benchmark scores.
* Metrics are computed at **full raw-point resolution** unless stated (voxel = 0.06 m sub-sampled point).
* Oracle numbers are **THEORETICAL UPPER BOUNDS — NOT ACTUAL LLM PERFORMANCE**; simulations are hypothetical.
* Single seed: no statistical-significance claims.

Cells marked **REMOTE-ONLY** need the processed datasets / prediction arrays on the GPU server and are skipped
automatically elsewhere; every other cell runs on the synchronised lightweight artifacts (Windows included).
""")
code("""
import os, sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown

def find_root():
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "results" / "analysis").exists():
            return p
    return Path(os.environ.get("PROJECT_ROOT", Path.cwd()))

ROOT = find_root(); RES = ROOT / "results"; ANA = RES / "analysis"
REMOTE = (ROOT / "datasets/processed/Toronto3D/L001/raw_to_sub.npy").exists()
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")
DS = ["Toronto3D", "ParisLille3D"]; MODELS = ["RandLANet", "PointNet2_MSG", "DGCNN", "KPConv"]
RUNS = [(d, m) for d in DS for m in MODELS]

def T(prefix):
    return pd.read_csv(sorted((RES / "tables").glob(prefix + "_*.csv"))[0])

OMITTED = ("Figure not included in the public repository: it renders Paris-Lille-3D point geometry, and the dataset "
           "licence (CC BY-NC-ND 3.0 FR) does not permit redistributing adapted material. Regenerate it locally with the "
           "licensed dataset (src/analysis/report_assets.py, src/inference/analysis.py).")
def F(name, width=950):
    p = RES / "figures" / f"{name}.png"
    if not p.exists():
        print(f"[{name}] " + OMITTED); return
    display(Image(filename=str(p), width=width))

def J(*parts):
    return json.load(open(ANA.joinpath(*parts)))

print("project root:", ROOT, "| remote artifacts available:", REMOTE)
""")

md("""
## 1. Research Objectives

The baselines serve two purposes. (i) They provide verified, protocol-consistent reference results for four
representative point-based architectures (PointNet++ MSG, DGCNN, rigid KPConv, RandLA-Net) trained from scratch on
XYZ coordinates only. (ii) Their per-point class distributions are the raw material for the future
*uncertainty-guided semantic reasoning* method (UGL-Net): if top-1 errors frequently keep the true class among the
top-2/top-3 candidates, and if such errors can be isolated with a small uncertainty budget, then a selective
reasoning step that chooses among a few candidates — using structure and context — could in principle improve
segmentation. This notebook measures how much of that premise holds, and where it fails.
""")

md("## 2. Experimental Setup")
code("""
env = json.load(open(ROOT / "outputs/previous_work/Toronto3D/RandLANet/environment.json")) if REMOTE else None
if env: print({k: env.get(k) for k in ("python", "torch", "cuda", "cudnn", "gpu") if k in env})
T("T04")
""")
md("""
Hardware/software (verified on 2026-12-12): one NVIDIA RTX 3090 24 GB (shared server), Python 3.10.22,
PyTorch 2.4.1+cu121 (CUDA runtime 12.1), bf16 autocast. Protocol (frozen before training): seed 42; XYZ relative
to the patch centre as the only input; 0.06 m voxel grid; class-weighted cross-entropy (1/sqrt(train frequency));
500 steps/epoch; min 50 / max 100 epochs, patience 20 on validation mIoU (min delta 0.001), one-time extension to
200 epochs if the best epoch is within the last 10 and improved by ≥ 0.005; best checkpoint = max validation mIoU
(voxel level). Augmentation: z-rotation, scaling 0.9–1.1, x-flip, jitter σ = 0.01 m. All eight runs used exactly
the frozen configuration (hash check), with no OOM reduction, no crash retry and no resume.

**Equal steps ≠ equal exposure.** Batch size and points per sample differ by architecture, so the number of sampled
points seen during training differs by a factor of ~4 (column `sampled_points_seen_1e9`): RandLA-Net saw 7.9–12.2 ×10⁹
points, the other models 2.6–3.8 ×10⁹.
""")

md("## 3. Dataset Statistics")
code("""
display(T("T01"))
F("A2_split_point_counts"); F("A1_class_distribution")
""")
code("""
p = J("verification", "protocol_checks.json")
rows = []
for d in DS:
    for s, r in p[d]["scenes"].items():
        if r["role"] == "train_pool":
            rows.append({"dataset": d, "scene": s, "min_train_val_distance_m": r["min_train_val_distance_m"],
                         "train_voxels_within_5m_of_val": r["train_voxels_within_5m_of_val"],
                         "val_voxel_purity_ceiling_OA": r["val_voxel_majority_ceiling_OA"]})
    rows.append({"dataset": d, "scene": "ALL (validation ceiling mIoU)", "val_voxel_purity_ceiling_OA": p[d]["val_voxel_majority_ceiling"]["OA"],
                 "min_train_val_distance_m": None, "train_voxels_within_5m_of_val": None})
display(pd.DataFrame(rows))
print({d: p[d]["class_weights_recomputed_from_train_only"] for d in DS}, "<- CE weights use training split only")
F("A3_validation_windows_gt_Toronto3D"); F("A3_validation_windows_gt_ParisLille3D")
""")
md("""
**Protocol verification.** Class mappings match the dataset files (Toronto-3D: 8 classes, raw 0 = unclassified →
ignore; Paris-Lille-3D coarse: 9 classes, raw 0 → ignore). Validation windows are contiguous segments along each
scene's principal axis; every training voxel is ≥ 5.00 m from every validation voxel (measured minimum 5.0009–5.0034 m).
Training patches are drawn from a KD-tree containing *training* voxels only, so no validation or held-out point can
enter a training input. Class weights were recomputed from training-split counts only. One protocol detail worth
reporting: the *position* of each validation window was chosen (once, before training) to match the scene's class
distribution using the training-pool labels — a split-design choice that does not leak information into the models.
The official Paris-Lille-3D test scenes are unlabelled and were never evaluated. Voxelisation limits full-resolution
accuracy only marginally (voxel-majority ceiling OA 0.996 / 0.999).
""")

md("## 4. Baseline Architecture Comparison")
code("""
display(T("T03"))
a = J("verification", "architecture_probes.json")
display(pd.DataFrame(a["Toronto3D"]["PointNet2_MSG"]["levels"]).assign(dataset="Toronto3D"))
display(pd.DataFrame(a["Toronto3D"]["KPConv"]["layers"]).assign(dataset="Toronto3D"))
print("DGCNN graph overlap with XYZ graph:", {d: {k: round(v, 3) for k, v in a[d]["DGCNN"].items() if "shared" in k} for d in DS})
""")
md("""
Measured probes (validation patches, CPU): **PointNet++** — the top-k ball query keeps two clearly different scales
(level-1 median effective radius 0.24 m vs 0.43 m on Toronto-3D); the radius constraint is active in 52–100 % of
small-scale groups, so MSG remains a genuine multi-scale grouping. **DGCNN** — layer-2/3 graphs share only 21–32 % of
edges with the XYZ graph and connect points up to ~4 m apart (90th percentile): the graph is dynamic as intended.
**KPConv** — the fixed cap of 40 neighbours truncates 1–23 % of radius neighbourhoods (≤ 7.6 % of neighbours dropped,
mainly in deep layers); kernel influence, shadow handling and skip/upsampling paths follow KPConv-PyTorch.
**RandLA-Net** — 65,536 → 16,384 → 4,096 → 1,024 → 256 → 128 points with k = 16, as in the official model; it already
exposes a 32-d per-point decoder feature and the encoder pyramid (`forward(..., return_features=True)`).
Full review: `results/BASELINE_ARCHITECTURE_REVIEW.md`.
""")

md("## 5. Experiment Verification")
code("""
display(T("T02"))
inv = json.load(open(RES / "verified_experiment_inventory.json"))
pd.DataFrame([{k: r[k] for k in ("run", "dataset", "model", "status", "epochs", "best_epoch", "stop_reason",
               "model_validity", "evaluation_verification")} | {"limitations": "; ".join(r["limitations"])} for r in inv["runs"]])
""")
md("""
All eight runs are **COMPLETED** and pass every check: finite losses, contiguous epochs, metrics in range; the
early-stopping/extension rules replayed independently reproduce each stop epoch and best epoch; both checkpoints of
every run load strictly into the model class with finite tensors and the expected parameter count; re-inference
with `best.pth` reproduces the logged best validation mIoU to 1e-9 (so all exported predictions come from the selected
checkpoint); and the full-resolution confusion matrices recomputed independently (own code **and** scikit-learn with
point weights) are **identical** to the saved ones for validation and held-out splits.
""")
code("""
# REMOTE-ONLY: independent recomputation of one run's full-resolution confusion matrix from raw arrays
if REMOTE:
    sys.path.insert(0, str(ROOT)); os.environ["PROJECT_ROOT"] = str(ROOT)
    from src.analysis.common import load_run_split, confusion_w, metrics_cm
    R = load_run_split("ParisLille3D", "PointNet2_MSG", "validation")
    cm = confusion_w(R["W"], R["pred_saved"].astype(int), 9)
    off = np.load(ROOT / "outputs/previous_work/ParisLille3D/PointNet2_MSG/metrics/confusion_matrix.npy")
    print("identical to saved confusion matrix:", np.array_equal(cm, off), "| mIoU", round(metrics_cm(cm)["mIoU"], 6))
else:
    print("skipped (needs remote prediction arrays)")
""")
md("""
**Oracle mapping values (1.000 / 0.991 and 1.000 / 0.998).** These are the pre-training *pipeline* checks: one-hot
ground truth is fed through coverage inference → propagation → reprojection. For RandLA-Net and KPConv every patch
point is predicted (N = M), so the voxel-level oracle is exactly 1.000. For PointNet++ and DGCNN only N = 4,096 of
M = 16,384 patch points are predicted and the rest receive the nearest predicted neighbour's logits, hence 0.991
(Toronto-3D smoke subset) / 0.998 (Paris-Lille-3D CPU check). This is a property of the dense block protocol, not a bug.
Reconstructed on the **full** validation split (CPU, identical patches): the dense pipelines are capped at OA 0.9896 /
mIoU 0.955 (Toronto-3D) and 0.9977 / 0.981 (Paris-Lille-3D) at full resolution, whereas voxelisation alone caps them
at 0.996 / 0.984 and 0.999 / 0.994. The dense-pipeline cap is a measurable handicap of PointNet++/DGCNN evaluation
(single coverage pass, no multi-pass voting). FP16 logits reproduce the fp32 argmax for ≥ 99.99 % of voxels; the
resulting metric change is < 1e-4.
""")

md("## 6. Overall Performance")
code("""
display(Markdown("**Validation (model-selection split, full resolution)**")); display(T("T05"))
F("B1_validation_overall")
display(Markdown("**HELD-OUT (local, not official, reporting only — never used for decisions)**")); display(T("T06"))
F("B3_heldout_overall")
""")
md("""
On validation, PointNet++ MSG is best on both datasets (mIoU 0.762 Toronto-3D, 0.899 Paris-Lille-3D), but on
Toronto-3D the four models lie within 3.3 pp (0.729–0.762) — well within what a single seed cannot resolve.
On Paris-Lille-3D the spread is larger (0.791–0.899). OA is high everywhere (0.935–0.986) because ground/road
dominate. These XYZ-only, from-scratch numbers are below published RGB/intensity-based results and must not be
compared with them as equals.
""")

md("## 7. Per-Class Performance")
code("""
display(T("T07a")); display(T("T07b")); F("B2_per_class_IoU_Toronto3D"); F("B2_per_class_IoU_ParisLille3D")
pc = T("T08"); display(pc.sort_values("IoU").head(10))
""")
md("""
**Road marking (Toronto-3D)** is essentially unlearnable from XYZ: validation IoU 0.00–0.05 and *training* IoU
0.00–0.17. Markings are paint on the road surface and differ from road only in intensity/colour, which the frozen
XYZ-only protocol removes. **Fence** (0.51–0.63) is the next hardest Toronto-3D class (confused with Building).
On Paris-Lille-3D the hardest classes are small street furniture — **Bollard** (0.58–0.72), **Barrier** (0.63–0.77)
and, for some models, **Trash can** (0.52–0.87) — confused with Building, Natural and Ground. Minority-class strength:
PointNet++ MSG is best on Paris-Lille-3D Pole, Bollard, Trash can, Car and Natural; on Toronto-3D it leads the thin/small
classes (Utility line, Pole, Fence) whereas RandLA-Net leads Road, Natural and Car.
""")

md("## 8. Training Convergence")
code("""
F("C1_convergence_Toronto3D"); F("C1_convergence_ParisLille3D")
rows = []
for d, m in RUNS:
    h = pd.read_csv(ANA / "histories" / f"{d}_{m}.csv"); v = J("verification", f"run_{d}_{m}.json")
    rows.append({"dataset": d, "model": m, "epochs": len(h), "best_epoch": int(h.val_mIoU.idxmax()) + 1,
                 "stop": v["replay"]["reason"], "extended": v["replay"]["extended"],
                 "val_mIoU_std_last20": h.val_mIoU.values[-20:].std(), "max_epoch_drop": v["history_checks"]["max_val_mIoU_drop"],
                 "train_voxel_mIoU": v["train_export"]["train_sub_metrics"]["mIoU"], "val_voxel_mIoU": v["validation"]["official_sub"]["mIoU"],
                 "hours": v["timings"]["training_wall_hours"], "hours_to_best": v["timings"]["hours_to_best_epoch"]})
conv = pd.DataFrame(rows); conv["train_minus_val"] = conv.train_voxel_mIoU - conv.val_voxel_mIoU; conv
""")
md("""
Stopping reasons were verified by replay: early stopping for 5 runs; Paris-Lille-3D PointNet++ MSG and DGCNN stopped at
the 100-epoch limit (extension not triggered: PointNet++ best epoch 82 outside the window; DGCNN gain 0.0014 < 0.005);
Toronto-3D DGCNN was extended to 200 and early-stopped at 117. **Paris-Lille-3D DGCNN** reached its best at the last
epoch under a cosine schedule that had just hit its floor — possibly under-trained, although the rule was applied
correctly. **KPConv** shows the least stable validation curves (std of val mIoU over the last 20 epochs 0.034–0.039 vs
0.003–0.007 for the other runs except Paris-Lille-3D DGCNN at 0.022; a single-epoch drop of 0.41 on Paris-Lille-3D) and a
training-region mIoU that barely exceeds (Toronto-3D) or falls below (Paris-Lille-3D) validation — consistent with noisy optimisation (SGD momentum 0.98, lr 1e-2, batch 6) rather than
divergence (no NaN/Inf, no collapse). Train–validation gaps are small (≈ 0.01–0.05 voxel mIoU): no strong overfitting.
""")

md("## 9. Confusion Matrix Analysis")
code("""
F("D1_confusion_matrices"); F("D2_confused_pairs"); display(T("T11"))
""")
md("""
Errors are dominated by a few pairs. Toronto-3D: Road ↔ Road marking accounts for 59–64 % of all validation errors,
followed by Building ↔ Natural, Building ↔ Fence and Road ↔ Car/Building. Paris-Lille-3D: Barrier ↔ Natural,
Barrier ↔ Building, Building ↔ Ground and Building ↔ Natural. Most of these are *semantically plausible* confusions
between adjacent structures, i.e. the kind of ambiguity that contextual reasoning could address — except Road marking,
which no geometric reasoning can resolve without intensity/colour.
""")

md("## 10. Point Cloud Visualization")
code("""
for d in DS: F(f"D4_gt_vs_pred_representative_{d}")
""")

md("## 11. Failure Case Analysis")
code("""
for d in DS: F(f"D5_errors_uncertainty_failure_{d}"); F(f"D3_errors_uncertainty_representative_{d}")
for d in DS: F(f"G1_spatial_error_clusters_{d}")
ex = ANA / "uncertainty" / "ParisLille3D_PointNet2_MSG_examples.csv"  # x, y, z columns not shown (dataset licence)
pd.read_csv(ex).drop(columns=["x", "y", "z"]).head(12) if ex.exists() else print("examples table: local file, not part of the public repository")
""")
md("""
Errors form spatially coherent patches (object borders, low street furniture, vegetation touching façades) rather
than isolated noise; uncertainty maps highlight the same patches. The representative examples above are actual
validation voxels with their top-3 candidates.
""")

md("## 12. Top-k Semantic Ambiguity")
code("""
display(T("T09")); display(T("T10")); F("E1_topk_accuracy"); F("E2_conditional_topk_recovery")
""")
code("""
rows = []
for d, m in RUNS:
    u = J("uncertainty", f"{d}_{m}.json")
    for c, v in u["topk"]["per_class"].items():
        rows.append({"dataset": d, "model": m, "class": c, "top1": v["top1_acc"], "top2": v["top2_acc"], "top3": v["top3_acc"],
                     "top2_recovery_of_errors": v["top2_recovery_among_errors"], "top3_recovery_of_errors": v["top3_recovery_among_errors"],
                     "main_competitor": v["competitors"][0]["class"] if v["competitors"] else None})
pcl = pd.DataFrame(rows); pcl[pcl.model == "PointNet2_MSG"]
""")
code("""
pat = []
for d, m in RUNS:
    for g, v in J("uncertainty", f"{d}_{m}.json")["patterns"]["groups"].items():
        pat.append({"dataset": d, "model": m, "pattern": g, **v})
pd.DataFrame(pat).pivot_table(index=["dataset", "pattern"], values=["share_points", "share_of_all_errors", "error_rate",
                              "top2_recovery_among_errors", "top3_recovery_among_errors"], aggfunc="mean")
""")
md("""
**Overall vs conditional top-k.** Overall top-2 accuracy is ≥ 0.989 for every run. More informative is the
*conditional* statistic: among top-1 errors, the true class is ranked 2nd for 86–91 % (Toronto-3D) and 66–87 %
(Paris-Lille-3D) of points, and lies within the top-3 for 95–97 % and 88–97 %. Only 3–12 % of errors have the true
class outside the top-3. Per class (top-2 recovery of that class's errors), the most recoverable ambiguities are Road marking → Road
(99–100 %, but not geometrically separable), Utility line ↔ Pole (65–97 %) and, on Paris-Lille-3D, Barrier ↔ Building
(85–92 %) and Building ↔ Ground/Natural (65–95 %). In contrast, errors on small Paris-Lille-3D objects are often **not**
recoverable within the top-2: Bollard 17–37 %, Pedestrian 21–48 % (top-3: 23–72 %), and for RandLA-Net/KPConv Pole and
Car 13–60 % — these objects are frequently absorbed by Barrier/Building with the true class ranked low. Pattern analysis (mean over models): *two-way* ties (p1 − p2 < 0.1, p3 < 0.05) are rare
(0.15–1.9 % of points) but 41–51 % wrong, and 91–100 % of their errors are top-2 recoverable — the ideal target for binary
disambiguation; *three-way* competitions (0.05–0.8 % of points, 53–65 % wrong) are recovered by top-2 in only 43–56 % of
cases and need top-3 candidates; *high-confidence errors* (max p ≥ 0.9) make up 12–35 % of all errors (61 % for
Toronto-3D KPConv) and are unreachable for any uncertainty-triggered mechanism.
""")

md("## 13. Prediction Uncertainty")
code("""
display(T("T12")); F("E6_error_detection_auroc")
for d in DS: F(f"E3_uncertainty_distributions_{d}")
""")
md("""
Error-detection AUROC is 0.77–0.85 on Toronto-3D and 0.96–0.98 on Paris-Lille-3D. The three scores are practically
equivalent (max difference ≈ 0.013 AUROC): entropy is marginally best on Toronto-3D for three of four models; maximum
probability / margin are marginally best on Paris-Lille-3D. The lower Toronto-3D AUROC is largely caused by Road marking:
those errors sit at the *same* moderate confidence as correct road points, so no point-wise score can isolate them.
We therefore keep the **top-2 margin** as the default trigger because it directly encodes the binary candidate choice
that the reasoning step would face, with entropy as an equivalent alternative.
""")

md("## 14. Calibration")
code("""
display(T("T13")); F("E4_reliability_diagrams")
""")
md("""
Paris-Lille-3D models and Toronto-3D KPConv are well calibrated (ECE ≤ 0.01). Toronto-3D RandLA-Net, PointNet++ and
DGCNN are clearly **under-confident** (ECE 0.065–0.072, almost entirely under-confidence; mean confidence 0.87–0.89 vs
accuracy 0.93–0.95). This is consistent with the class-weighted loss pushing probability mass from Road towards the
(geometrically identical) Road marking class on every road point. Post-hoc temperature scaling, fitted on the first
half of each validation window and evaluated on the spatially separate second half, gives T ≈ 0.68–0.71 and reduces ECE
from ≈ 0.07 to ≈ 0.03 (NLL also decreases); for already-calibrated models T ≈ 0.8–1.1 changes little. Uncalibrated
predictions remain the reference; calibrated values are analytical only.
""")

md("## 15. Selective Prediction Analysis")
code("""
F("E5_risk_coverage"); F("F1_error_capture"); F("F2_candidate_recovery")
b = T("T14"); display(b[b.score.isin(["margin", "random"]) & b.rule.str.contains(" 5%| 10%| 20%")])
th = T("T14b"); display(th[th.score == "margin"].groupby(["dataset", "rule"])[["selected_pct", "errors_captured_pct", "error_rate_in_selection"]].mean())
""")
md("""
A small budget captures a large share of errors on Paris-Lille-3D: the 5 % most uncertain points (by margin) contain
65–86 % of all errors (10 %: 86–97 %), versus 5 % / 10 % for matched random selection. On Toronto-3D the same budgets
capture 24–31 % and 37–49 %, because Road-marking errors are not concentrated at low margin. Among the selected errors (5–20 % budgets),
the true class is in the top-2 for 65–94 % and in the top-3 for 87–98 %. Threshold grids show the usual trade-off:
`p1 − p2 < 0.1` selects 0.2–2.3 % of points with error rates of 44–58 %, capturing 5–18 % of all errors. All thresholds are preliminary and were
explored on validation only.
""")

md("## 16. Oracle Refinement (THEORETICAL UPPER BOUND — NOT ACTUAL LLM PERFORMANCE)")
code("""
o = T("T15"); display(o)
F("F3_oracle_dmIoU_vs_budget"); F("F4_oracle_dOA_vs_budget"); F("F5_per_class_oracle_gain")
""")
code("""
sim = T("T19"); display(sim[(sim.selection == "margin_10pct")].pivot_table(index=["dataset", "model"], columns=["k", "success_rate"], values="dmIoU_pp"))
F("F6_simulated_success_rate")
""")
md("""
The oracle corrects a selected error iff its true class is within the top-k; refined mIoU is computed from the updated
confusion matrix (not inferred from top-k accuracy).
* **Global top-2 / top-3 oracle**: +20.5 to +22.2 / +22.6 to +25.6 pp mIoU on Toronto-3D — but only +7.9 to +9.2 / +10.0 to
  +12.5 pp when corrections *to Road marking* are excluded; +6.5 to +13.6 / +8.6 to +17.6 pp on Paris-Lille-3D.
* **Selective top-2 oracle, 10 % margin budget**: +7.4 to +8.7 pp mIoU on Toronto-3D (+3.3 to +7.4 pp excluding Road
  marking) and +6.3 to +13.1 pp on Paris-Lille-3D (OA +1.1 to +1.9 pp), versus +0.6 to +2.1 pp for matched random selection.
  On Paris-Lille-3D, a 5 % budget already yields 73–90 % of the global top-2 oracle gain.
* **Imperfect-reasoning simulation** (hypothetical success rate s, damage to correct points included): with a 10 % budget
  and top-2 candidates the expected mIoU change is negative for s ≤ 0.5 everywhere; break-even requires s ≈ 0.55–0.7 on
  Toronto-3D (≈ 0.8 for KPConv) and **s ≈ 0.85–0.95 on Paris-Lille-3D** (PointNet++ MSG: still −1.7 pp at s = 0.9),
  where most selected points are already correct.
  Applying any reasoner globally is harmful even at s = 0.9.
""")

md("## 17. Structural and Spatial Error Analysis")
code("""
display(T("T18")); F("G3_error_vs_structure")
for d in DS: F(f"G2_descriptor_distributions_{d}")
s = J("structure", "ParisLille3D_PointNet2_MSG.json")
pd.DataFrame([{"pair": p["pair"], "errors": p["errors_with_pair_as_top2"], "model_prob_AUC": p["model_prob_AUC_uncertain"],
               "best_descriptors": p["best_descriptors_uncertain"]} for p in s["pair_separability"]])
""")
md("""
* **Clustering**: a neighbour of an error voxel is itself wrong 13–39× more often than the base rate; uncertainty is
  also clustered (8–9× for the 10 % most uncertain voxels, both datasets).
* **Boundaries**: 2.3–4.6 % of voxels lie on ground-truth class boundaries yet hold 10–37 % of the errors
  (boundary error rate 24–42 % vs 1.5–5 % inside objects).
* **Object size / sparsity / height**: error rates peak for mid-size GT segments (100–10k voxels: cars, fences, barriers,
  street furniture) and are lowest for very large segments (> 10k voxels: ground, façades); the sparsest density quintile has
  2–5× the error rate of the densest, and the 0.3–3 m height band is the hardest.
* **Descriptors** (label-free; labels used only for evaluation): inside the uncertain set, verticality, l3/scattering
  and relative height separate the dominant confused pairs only moderately (best single-descriptor AUC mostly 0.59–0.77),
  typically *below* the model's own probability (AUC 0.80–0.94 for the dominant Paris-Lille-3D pairs). Road vs Road
  marking is not separable by geometry (descriptor AUC ≤ 0.78, ≤ 0.63 for three models). Exceptions where a descriptor
  beats the model: Road vs Car (verticality 0.90 vs 0.67–0.80), Road vs Natural for DGCNN (l3 0.86 vs 0.56) and
  Ground vs Building for KPConv (relative height 0.84 vs 0.81) — candidates for cheap geometric checks.
* **Region-level feasibility**: grouping the 10 % most uncertain voxels with 0.25 m connectivity gives 4–17 k regions;
  82–98 % of uncertain voxels fall into regions of ≥ 10 voxels; per-region requests would be 10–28× (Toronto-3D) and
  80–107× (Paris-Lille-3D) fewer than per-voxel requests. However, candidate-pair consistency inside regions is only
  0.67–0.68 on Paris-Lille-3D and a *single label per region* would recover only 44–64 % of the point-level oracle gain on
  Toronto-3D, and would be harmful for three of four Paris-Lille-3D models (regions straddle object boundaries). Regions are thus useful as *context
  and batching units*, while decisions must stay point- or sub-region-level (e.g. geometry-aware superpoints).
""")

md("## 18. Computational Efficiency")
code("""
display(T("T17")); F("H1_efficiency"); F("H2_accuracy_efficiency")
""")
md("""
Recorded measurements (shared RTX 3090; forward latency excludes data loading). PointNet++ MSG is the cheapest to train
(1.2–1.8 h, 1.5 GB) and DGCNN the smallest (0.98 M parameters) but the slowest per point (0.72 M points/s, k-NN on 4,096
points); RandLA-Net has the highest forward throughput (4.4 M points/s) with full-resolution 65,536-point inputs;
KPConv is the largest (18.3 M parameters, 147 MB checkpoints). Input sizes differ (65,536 vs 16,384 vs 4,096 points per
sample), so speed comparisons are per point, not per patch. No additional GPU benchmark was run (recorded values suffice
and the GPU was in use by another project).
""")

md("## 19. Implications for Future Research")
md("""
**Evidence supporting uncertainty-guided reasoning.** (1) Top-1 errors mostly keep the true class at rank 2 (66–91 %) or
within the top-3 (88–97 %). (2) On Paris-Lille-3D, uncertainty is highly informative (AUROC 0.96–0.98) and a 5–10 % budget
captures 65–97 % of the errors. (3) The theoretical selective top-2 oracle at 10 % is worth +6 to +13 pp mIoU, 3.5–12× more
than matched random selection. (4) Errors are spatially clustered at boundaries and around small vertical structures, which is
the kind of context a structured reasoning step could use.

**Evidence challenging it.** (1) On Toronto-3D, most recoverable ambiguity is Road vs Road marking — a colour/intensity
distinction that is invisible in XYZ; no reasoning over geometry can recover it, and it inflates every oracle number.
(2) A realistic reasoner must be *very* accurate: break-even needs s ≈ 0.85–0.95 on Paris-Lille-3D at a 10 % budget.
(3) Simple label-free descriptors carry less information than the network already has; the model's own probability is
the strongest single signal. (4) Region-level single decisions are unsafe. (5) Nothing here shows that an LLM adds value
beyond confidence thresholding, temperature scaling, geometric rules or a small learned refinement head.

**Recommended structural branch (provisional, single seed): PointNet++ MSG**, with RandLA-Net retained as the scalable
alternative. PointNet++ MSG leads on validation mIoU (both datasets), small-object IoU, top-2/top-3 coverage of errors
(only 3 % of errors outside the top-3 vs 12 % for RandLA-Net on Paris-Lille-3D), Toronto-3D error-detection AUROC and training
cost. Its weakness is the single-pass 4,096-of-16,384 inference (75 % of block points receive propagated rather than native
distributions); multi-pass coverage inference must be added before use. RandLA-Net offers native full-resolution
predictions, the highest throughput, the best Paris-Lille-3D AUROC (0.981) and already exposes per-point features, but has
lower top-3 recall on Paris-Lille-3D and never predicts Road marking. Criteria table: internal planning notes (not published).

**Preliminary assessment: PROMISING_BUT_REQUIRES_FURTHER_EVIDENCE.**
""")

md("## 20. Limitations and Conclusions")
md("""
* **Single seed (42)**: rankings within a few pp (all Toronto-3D models) are not statistically resolved.
* **Approximate re-implementations** in pure PyTorch (radius-scaled PointNet++, fixed-cap rigid KPConv, XYZ-only DGCNN/
  RandLA-Net); not exact paper reproductions; XYZ-only inputs make published RGB/intensity numbers incomparable.
* **Protocol differences**: local spatial validation windows and local held-out scenes (L002, Lille2) instead of official
  test servers; held-out numbers are reporting-only.
* **Evaluation protocol**: single coverage pass; PointNet++/DGCNN use 4,096-of-16,384 sampling with nearest-neighbour
  propagation (measured full-resolution cap mIoU 0.955 on Toronto-3D validation).
* **Training issues (not defects)**: KPConv optimisation noisy; Paris-Lille-3D DGCNN possibly under-trained at the 100-epoch
  limit; unequal sampled-point exposure across models.
* **Analysis assumptions**: oracle = ideal candidate choice; simulation = assumed success rates with uniform failure
  modes; structural analysis at voxel level with simple k-NN descriptors; region grouping with a fixed 0.25 m link.

**Conclusion.** All eight baselines are complete, technically valid and independently verified. Ambiguity is real and
largely *recoverable in the top-2/top-3* on Paris-Lille-3D, but a substantial part of Toronto-3D's ambiguity is not
recoverable from geometry, and the precision required from any reasoner is high. The next stage should first establish
strong non-LLM selective-refinement baselines and only then test whether structured LLM reasoning improves on them.
""")

# =====================================================================================================================
# SUPPLEMENTARY S1 (Stage 03, added 2026-12-12). Sections 1-20 above are unchanged.
# =====================================================================================================================
md("""
---
# Supplementary S1 — PointNet++ MSG multi-pass coverage inference (Stage 03)

*Added after the original analysis; sections 1–20 above are unchanged and still describe the official single-pass
evaluation.* Same frozen PointNet++ MSG checkpoints (SHA-256 verified identical before/after), **no retraining**.

**Protocols (same coverage blocks of 16,384 voxels; label-independent; bf16; batch of 16 inputs of 4,096 points)**
* `single_pass` — reference = official evaluation: one random 4,096-of-16,384 subset per block, logits NN-propagated to
  the rest of the block; reproduces the official confusion matrices **exactly** (validation and held-out, both datasets).
* `multipass_r1` — each block is permuted (seed `[20261212, block, r]`) and split into 4 disjoint 4,096-point subsets; every
  block point is predicted directly once per block; only direct logits are averaged (no propagation, fill-ups not counted).
* `multipass_r2` — two such partitions per block (8 forward passes/block).
* `propagated_x8` — **post-hoc compute-matched control (validation only, run after freezing)**: 8 independent random subsets
  per block, each NN-propagated like the reference, logits averaged. Same 8 passes/block as `multipass_r2`, without
  guaranteed direct coverage.

**Pre-registered freezing rule (validation only):** freeze `multipass_r2` if its full-resolution mIoU exceeds
`multipass_r1` by ≥ 0.20 pp on both datasets, else `multipass_r1`. Held-out (L002, Lille2) evaluated once afterwards,
reporting only. Multi-pass uses a **larger inference budget** (4×/8× forward passes); future UGL-Net comparisons must use
the same inference protocol and a comparable budget.
""")
code("""
IR = RES / "inference_refinement"
def TI(prefix):
    return pd.read_csv(sorted((IR / "tables").glob(prefix + "_*.csv"))[0])
def FI(name, width=950):
    p = IR / "figures" / f"{name}.png"
    if not p.exists():
        print(f"[{name}] " + OMITTED); return
    display(Image(filename=str(p), width=width))
print(json.dumps(json.load(open(IR / "frozen_protocol.json")), indent=1)[:1500])
print("tests all passed:", json.load(open(IR / "tests.json"))["all_passed"])
run = json.load(open(IR / "stage03_run.json")); print("checkpoints unchanged:", run["checkpoints_unchanged"])
""")
md("## S1.1 Overall validation comparison and absolute differences")
code("""
display(TI("R01")[["dataset", "protocol", "OA", "mIoU", "mAcc", "macro_F1", "top2", "top3", "ECE15", "AUROC_margin",
                   "voxel_direct_cov", "forward_inputs", "e2e_s", "peak_GPU_GB"]])
display(TI("R02"))
""")
md("## S1.2 Per-class IoU")
code("""
display(TI("R04")); FI("RF1_per_class_iou_change")
""")
md("## S1.3 Direct-prediction coverage (block, voxel, raw)")
md("""
Raw points are never predicted directly by any protocol: each raw point inherits the prediction of its 0.06 m voxel
(`raw_to_sub`). The raw-level column is the share of labelled raw points whose voxel received ≥ 1 direct prediction.
""")
code("""
display(TI("R05")); FI("RF2_direct_coverage")
""")
md("## S1.4 Inference efficiency")
code("""
display(TI("R06")); FI("RF4_accuracy_vs_compute", 800)
""")
md("## S1.5 Top-k recovery, error detection and calibration")
code("""
display(TI("R07"))
""")
md("## S1.6 Updated uncertainty-selection / oracle analysis (THEORETICAL UPPER BOUND — NOT ACTUAL LLM PERFORMANCE)")
code("""
o = TI("R08"); display(o[o.selection.isin(["margin 2%", "margin 5%", "margin 10%", "random 10%", "all 100%"])])
FI("RF3_oracle_vs_budget")
""")
md("## S1.7 Representative segmentation maps (validation; crop chosen geometrically, not from labels or predictions)")
code("""
FI("RF5_maps_Toronto3D", 1100); FI("RF5_maps_ParisLille3D", 1100)
""")
md("## S1.8 Held-out reporting (evaluated once after freezing; never used for decisions; not official benchmark scores)")
code("""
display(TI("R03")[["dataset", "protocol", "OA", "mIoU", "mAcc", "macro_F1", "top2", "top3", "AUROC_margin", "e2e_s"]])
""")
code("""
# REMOTE-ONLY: the single-pass reference re-run reproduces the official confusion matrices bit-exactly
if REMOTE:
    for d in DS:
        for sp, off in [("validation", "confusion_matrix.npy"), ("heldout", "heldout_confusion_matrix.npy")]:
            a = np.load(ROOT / f"outputs/inference_refinement/PointNet2_MSG/{d}/single_pass/{sp}/confusion_matrix_full_resolution.npy")
            b = np.load(ROOT / f"outputs/previous_work/{d}/PointNet2_MSG/metrics/{off}")
            print(d, sp, "reference == official:", np.array_equal(a, b))
else:
    print("skipped (prediction arrays are kept on the GPU server)")
""")
md("""
## S1.9 Findings (validation; single seed — no significance claims)

* **Coverage.** Single-pass predicts only 25 % of each block directly; at voxel level 49.3 % (Toronto-3D) / 50.1 %
  (Paris-Lille-3D) of validation voxels never receive a direct prediction. Both multi-pass variants give 100 % direct
  voxel coverage (≥ 1 resp. ≥ 2 direct predictions per voxel).
* **mIoU.** `multipass_r1` (4×) does **not** help (−0.24 / −0.03 pp). `multipass_r2` (8×) gives +0.45 / +0.64 pp mIoU,
  +0.29 / +0.19 pp OA. Frozen protocol by the pre-registered rule: **`multipass_r2`**.
* **Control.** The post-hoc compute-matched control `propagated_x8` scores higher still (+1.12 / +1.30 pp mIoU) with
  98 % voxel direct coverage. The accuracy gain is therefore mainly an **ensembling effect of more forward passes**, not a
  consequence of complete direct coverage. Direct coverage remains valuable for UGL-Net because it gives every point its
  own native distribution; the control was not used to change the frozen protocol and was not run on held-out.
* **Classes.** `multipass_r2` helps Barrier (+3.9 pp), Trash can (+2.0), Utility line / Car / Natural (≈ +1.0); hurts
  Pole on Paris-Lille-3D (−1.1), Road marking and Fence on Toronto-3D (≈ −0.5).
* **Top-k / uncertainty.** Top-2 recovery among errors +0.7 / +1.5 pp; error-detection AUROC essentially unchanged
  (+0.002 / −0.001); ECE worse on Toronto-3D (0.064→0.069), better on Paris-Lille-3D (0.0050→0.0033); NLL and Brier improve.
* **Compute.** 8× forward passes; end-to-end validation time 2.1→10.6 s / 4.3→25.8 s (≈ 5–6×); peak GPU memory unchanged
  (≈ 0.6 / 0.7 GB).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (lidar-pt24)", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/02_Previous_Work_Results.ipynb")
print("written", len(cells), "cells")
