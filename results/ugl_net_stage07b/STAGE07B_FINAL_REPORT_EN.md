# Stage 07B — Dynamic LG-CPAR: final report (English)

**Final status: `STAGE07B_COMPLETED_NO_IMPROVEMENT`** — frozen-rule outcome **D (no meaningful improvement)**;
selected method **E2** (unchanged); final-evaluation readiness: NOT_RECOMMENDED_WITHOUT_FURTHER_EVIDENCE.

Validation split only (the held-out scenes were never evaluated). No API request (Stage 07B spend USD 0.00).
Thresholds are practical screening rules frozen before training (FROZEN_STAGE07B_PROTOCOL.json, sha256
`a29a6ec8f347b38299ca4e96b103c8353161b2c041c62d792d54b4c81e9d8f65`, private commit f3fab688); they are not
significance tests. The paired 20 m spatial-block bootstrap captures spatial evaluation uncertainty only.

## A. Implementation
* Dynamic CPAR inserted between the E2 context normalisation and the unchanged E2 context branch. Conditioning
  `u = [z-scored context x | e1(top1) | e2(top2)]` → encoder (D+32 → 64 → 32, SiLU) → modulation head `a(u)`
  (zero init) and gate `g(u) = σ(·)` (initial 0.5). `log w = 0.35·centre(g ⊙ tanh a) + 0.30·centre(g ⊙ P[c1,c2])`,
  `w = exp(log w)`; protected confidence columns keep weight 1 (they remain conditioning inputs).
* Variants differ only in the frozen prior buffer P (Stage 07R banks, hashes re-verified): E5-Dynamic (neutral),
  E6-Dynamic-Rule (rule), E6-Dynamic-LG (GPT). Loss, class weights, data and sampler identical to E2.
* Parameters: +9,076 (Toronto, 117,941 vs 108,865; +8.3 %) and +9,204 (Paris, 118,357 vs 109,153; +8.4 %);
  identical across the three variants. Common initial weights == historical E2 `initial.pth` for all 18 models;
  E5 at initialisation reproduces E2 exactly (max |Δ logit| = 0). The gate at 0.5 halves the initial prior strength
  of static CPAR (measured ratio 0.50 for Rule and GPT on both datasets).
* Verification: 158 architecture checks, 166/166 tests (26 new Stage 07B tests), GPU smoke 6/6, checkpoint
  resume OK, pre-freeze analysis code-path dry run on smoke checkpoints OK (not used for any choice).

## B. Inventory
18/18 primary runs completed (3 variants × 2 datasets × seeds 42/123/2027), detached tmux controller
`<TMUX_SESSION>` (S00–S14 all OK). Outputs: 20 tables (CSV/MD/TeX + xlsx), 13 figures (PNG 300 dpi +
PDF), 9 topic reports, COMPARISONS.json, STAGE07B_SUMMARY.json, EXPERIMENT_REGISTRY.json, notebooks 03/04 sections
(previous versions archived as `*_pre_stage07b.ipynb`).

## C. Matched validation comparison — Table A (best checkpoint ≤ 50 epochs; mean ± SD over 3 seeds)

| Method | Toronto mIoU | Toronto OA | Paris mIoU | Paris OA |
|---|---|---|---|---|
| E0 (frozen backbone) | 76.66 | 93.77 | 90.54 | 98.83 |
| E1 | 77.28 | 90.47 | 91.33 | 98.86 |
| E2 (selected) | 77.88 ± 0.03 | 93.31 | 91.29 ± 0.12 | 98.86 |
| E3-CPAR (static, neutral) | 77.85 ± 0.01 | 93.24 | 91.34 ± 0.03 | 98.87 |
| E4-Rule (static) | 77.85 ± 0.01 | 93.15 | 91.32 ± 0.00 | 98.86 |
| E4-LG (static) | 77.88 ± 0.04 | 93.26 | 91.37 ± 0.13 | 98.86 |
| **E5-Dynamic** | 77.85 ± 0.02 | 93.23 | 91.28 ± 0.06 | 98.86 |
| **E6-Dynamic-Rule** | 77.91 ± 0.04 | 93.41 | 91.30 ± 0.06 | 98.86 |
| **E6-Dynamic-LG** | 77.85 ± 0.02 | 93.26 | 91.30 ± 0.04 | 98.86 |

Δ mIoU vs E2 (pp): Toronto E5 −0.04, E6-Rule +0.02, E6-LG −0.03; Paris E5 −0.01, E6-Rule +0.01, E6-LG +0.01.
Table B (adaptive, best.pth) is identical to Table A for all 18 runs (no best epoch after 50).

## D. Adaptive training
17/18 runs early-stopped at epoch 50 (25,000 updates); Paris E6-Dynamic-Rule seed 2027 continued to epoch 61
(30,500 updates, best epoch 50). 0 runs reached epoch 100, 0 extensions beyond 100 → Table A ≡ Table B. Best epochs
1–50 (several very early: 1, 3, 3, 4), i.e. validation mIoU is essentially flat after a few epochs. Training
≈ 4.6 min per run (≈ 1.6 GPU-hours total). Final LR 8.6e-4 (7.96e-4 for the 61-epoch run); cosine horizon 200,
no restart. Note: the best checkpoint follows any strict improvement, while the early-stopping counter is reset only
by gains ≥ 0.001 (historical controller), so a late best epoch (e.g. 45) can still stop at 50.

## E. Scientific comparisons (Table A, seed-paired; mean pp, W/T/L with tie 0.05 pp, 95 % block-bootstrap CI)

| Comparison | Toronto | Paris |
|---|---|---|
| A: E5-Dyn − E2 | −0.036, 0/2/1, [−0.104, +0.015] | −0.011, 1/1/1, [−0.133, +0.119] |
| B: E5-Dyn − E3-CPAR | −0.006, 0/3/0 | −0.063, 0/1/2 |
| B: E6-Dyn-Rule − E4-Rule | +0.060, 1/2/0 | −0.025, 0/2/1 |
| B: E6-Dyn-LG − E4-LG | −0.025, 0/3/0 | −0.073, 0/2/1 |
| C: E6-Dyn-Rule − E5-Dyn | +0.060, 1/2/0, [+0.017, +0.108] | +0.019, 0/3/0 |
| D: E6-Dyn-LG − E5-Dyn | +0.007, 0/3/0 | +0.019, 2/0/1 |
| **E: E6-Dyn-LG − E6-Dyn-Rule (primary)** | **−0.053**, 0/2/1, [−0.116, +0.020] | **+0.001**, 1/1/1, [−0.143, +0.150] |

No variant is meaningful vs E2 (rule: ≥ +0.50 pp, OA ≥ −0.20 pp, ≥ 2/3 seeds positive, no class < −1 pp) on either
dataset; LG is not promising on either dataset (needs ≥ +0.10 pp vs both Dyn and Dyn-Rule). The language prior gives
no advantage over the deterministic rule prior; on Toronto the rule prior is slightly ahead. Dynamic vs static
differences are ≤ 0.07 pp in magnitude and do not isolate sample adaptation from the ≈ 9k added parameters.

## F. Error analysis
* Net corrected raw points (seed mean): Toronto E2 −18,320, E5 −21,586, E6-Rule −14,366, E6-LG −20,510; Paris E2
  +4,306, E5 +3,438, E6-Rule +4,328, E6-LG +4,004. Toronto switching remains net-harmful for every method; E6-Rule
  has the fewest harmful switches (56,137 vs 61,832 for E2) but this does not translate into a meaningful mIoU gain.
* Toronto 7-class mIoU (excl. Road_marking): E2 87.39, E5 87.35, E6-Rule 87.43, E6-LG 87.37. Road_marking IoU stays
  ≈ 11.2–11.3 % for all Dynamic variants (E2 11.33); no Dynamic variant changes the Road/Road_marking confusion.
* Secondary operating points (Toronto 2 %/0.30, Paris 2 %/0.75): Dynamic variants within ±0.03 pp of E2 (mIoU).
* Worst per-class mean ΔIoU vs E2: −0.12 to −0.33 pp (within the 1 pp class rule).

## G. Dynamic behaviour (descriptive; not causal importance)
* Gates moved from 0.5 to mean 0.75–0.96 and 27–81 % of gate values saturate (< 0.05 or > 0.95), mostly towards 1.
* Sample adaptation is real but secondary: 19–44 % of the log-weight variance is within ordered pairs; mean
  within-pair SD 0.08–0.16 vs between-pair SD 0.15–0.26.
* The learned term dominates the effective prior term (|learned| ≈ 0.16–0.26 vs |prior| ≈ 0.06–0.10 in log w).
* Gate vs uncertainty margin: Spearman ρ −0.19 to −0.44 (larger gates for smaller Top-1/Top-2 margins). Gate means
  are nearly identical for voxels E2 classifies correctly vs wrongly (e.g. 0.90 vs 0.89) — the gate does not
  single out E2 errors.
* Inference-only interventions on E6-Dyn-LG: Toronto neutral +0.05, rule +0.08 pp (but OA −0.23 pp and ≈ 9k fewer
  net corrected points), shuffled GPT −0.04, magnitude-matched GPT +0.003, gate=0.5 −0.03, gate=1 −0.08 pp; Paris
  neutral −0.12, rule −0.05, shuffled GPT −0.17, gate=0.5 −0.08, gate=1 −0.04 pp. The trained models depend on the
  prior they were trained with (Paris), but training with the GPT prior is not better than training with the rule or
  neutral prior (section E).

## H. Efficiency (RTX 3090, shared)
Cached refinement head on full validation: Toronto 0.081 s (E2) → 0.095 s (+17 %); Paris 0.199 s → 0.234 s
(+18 %); ≈ 19.6–19.8 M voxels/s. End-to-end inference is dominated by backbone feature extraction (≈ 40 s Toronto,
≈ 76 s Paris), so the overhead is < 0.1 %. Training 5.4–5.5 s/epoch vs 4.6 (E2); peak VRAM +0.17 GB. The prior
buffer is 2.5 KB (Toronto) / 3.2 KB (Paris); offline inference needs no OpenAI SDK, key or network (check passed).

## I. Financial
Historical cumulative spend USD 0.9196; Stage 07B additional spend **USD 0.00** (no request, key never read);
outstanding reservations 0.00; remaining safe application budget **USD 3.3804** (application-side ledger, not a
provider-verified balance). Ledger file hash unchanged (S14).

## J. Limitations
Validation only; 3 seeds; practical thresholds, no significance testing; the bootstrap reflects spatial variation
only; several best checkpoints come from very early epochs, so checkpoint-selection noise is of the same order as
the method differences; Dynamic vs static confounds sample adaptation with added capacity; gate statistics are
descriptive and use ground truth only as a local diagnostic; interventions are inference-only; the GPT and rule banks
are generic class-pair knowledge from Stage 07R (no new knowledge was generated); post-completion changes were limited
to report presentation (table headers, figure layout, one explanatory note) — analysis, thresholds and the decision
were not changed.

## K. Recommendation
Keep **E2**. Under the frozen rules the class-pair semantic-prior modulation direction — static (Stage 07R) and
sample-adaptive (Stage 07B), with neutral, rule or GPT priors — shows no meaningful improvement and no LLM
advantage; continuing it is not recommended. Stage 08 was not executed.
Alternative (recommendation only, **not implemented**, requires the research owner's authorisation): target the
dominant measurable failure — net-harmful switching on Toronto-3D (E2 −18,320 net raw points) — with an
error-aware switch-acceptance policy (e.g. per-candidate-pair switch thresholds or abstention calibrated on the
existing cross-fitted E2 predictions), evaluated with the same frozen-protocol discipline.

## L. Execution status
`STAGE07B_COMPLETED_NO_IMPROVEMENT`. S00–S14 OK; 18/18 runs; integrity unchanged (historical checkpoints, files,
Knowledge Banks, ledger); no controller process left running; tmux session left at its idle shell. Code and frozen
protocol committed locally (branch research/ugl-net-stage05, not pushed); checkpoints and sample-level arrays remain
private on the remote HDD.
