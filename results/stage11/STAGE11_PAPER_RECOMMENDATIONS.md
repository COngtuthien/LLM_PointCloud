# Stage 11 - Paper recommendations (six-page IEEE conference paper)

_Generated 2026-12-23T10:42:34+07:00 from results/stage11/tables. This is not a manuscript rewrite; it does not change the architecture and lists no unexecuted experiment as completed._

## 1. Supervisor request A: independent LLM ablation

- **Evidence.** Architecture-matched Neutral Prior controls exist for all 36 backbone x dataset x seed cells.
  - LG − Neutral, held-out, 12 cell means: +0.019 pp, 95 % t-CI [-0.085, +0.123], sign-flip p = 0.699.
  - Validation: +0.004 pp, CI [-0.038, +0.047].
  - Pairs W/T/L (held-out): 17/7/12.
  - The Rule prior exists only in the historical single-backbone protocol (Stage 08 T15).
- **Verdict:** an independent advantage of the language-generated prior is **not demonstrated**.
- **Recommended wording:** "The class-pair modulation with a neutral prior already yields most of the gain; replacing the neutral prior by the LLM-generated prior changes mIoU by +0.02 pp on average (not significant)."
  - Report this as an ablation with honest null results rather than a contribution.

## 2. Supervisor request B: runtime, robustness, generalization

- **Generalization (strong, retain):** 12/12 cells improve in all 3 seeds on held-out (36/36 pairs; 11/12 cells if |Δ| ≤ 0.05 pp counts as a tie).
  - Validation: 11/12 cells positive in all seeds; negative pairs: LitePT / Toronto-3D seed 123 (-0.08 pp).
  - Use one compact table: Backbone | Base | Neutral | LG-CPAR | Δ (mean ± SD) for both datasets, from T11E_05_cross_backbone_compact.csv.
- **Runtime (retain, with exact protocol).** 11A warm full-scene overhead vs E0:
  - Full Context: +134.4 % (Toronto) / +133.8 % (Paris).
  - Selective Context: +11.7 % / +10.1 %.
  - Head-only latency: ≤ 3.3 ms for 65,536 candidates.
  - State the GPU, bf16, warm/cold definitions, and that Selective-Context accuracy was not measured.
- **Robustness (revise):**
  - Present as a preliminary single-backbone study: PointNet++ seed 42, 3 corruption seeds, custom corruptions.
  - Report the negative Gaussian-noise result explicitly.
  - Do not claim improved robustness. Claim at most that the gain is partly preserved under point dropout, density change and occlusion.

## 3. Supervisor request C: methodological novelty

- **Defensible novelty:**
  - A plug-in, uncertainty-gated top-2 class-pair refinement head with ~0.11 M parameters on frozen backbones.
  - Shown to transfer across six heterogeneous architectures with an adapter-only interface.
  - The LLM component is an offline, one-off knowledge bank (USD 0.25, 0 online calls).
  - Its value must be framed as interpretability or prior specification, not as an accuracy gain.
- **Avoid** SOTA framing: PTv3 / LitePT alone outperform PointNet++ + LG-CPAR.

## 4. Recommended tables and figures (6-page budget)

1. **Table:** previous-work comparison, 6 backbones x 2 datasets, held-out mIoU/OA mean ± SD (T11E_01 or T11B_00).
2. **Table:** compact cross-backbone LG-CPAR table with the Neutral Prior column (T11E_05).
3. **Table (small):** historical ablation E0 → E1 → E2 → E3-CPAR → E4-Rule → E4-LG.
   - Labelled as the single-backbone protocol (T11E_02).
4. **Figure:** Fig11C_02_cross_backbone_delta_mIoU (paired deltas, seeds as dots) or FigS11_01_llm_contribution.
   - Pick one if space is short; FigS11_01 answers request A directly.
5. **Figure:** FigS11_03_full_vs_selective_runtime (runtime breakdown).
6. **Optional / supplementary:**
   - Fig11D_05_robustness_summary.
   - FigS11_06_corrected_vs_introduced_errors.
   - FigS11_02 per-class heatmaps (one per dataset; class sets differ).

## 5. Claims to retain, revise or remove

| Claim | Action | Evidence |
|---|---|---|
| LG-CPAR improves mIoU across backbones | Retain (descriptive) | 12/12 cells positive in all seeds on held-out (T11C_05, T11E_05) |
| Small parameter / latency overhead of the head | Retain | T11A_01, T11C_08 |
| End-to-end overhead is moderate | Revise: give the numbers per context mode | T11E_08 |
| LLM prior gives an independent accuracy gain | Remove / reframe as null result | T11E_06 |
| Improved robustness | Remove; replace with 'gain partly preserved; negative under strong noise' | T11E_10 |
| Selective Context preserves accuracy | Remove until verified; keep the runtime claim only | T11E_09 |
| State-of-the-art | Remove | T11B_04 (PTv3/LitePT higher) |
| Statistical significance | Remove; describe as 3-seed descriptive results on one held-out scene per dataset | - |

## 6. Evidence still missing before submission (not executed; would need approval)

- Direct Full-vs-Selective output and accuracy comparison (CPU-only possible).
- An untouched test scene: the held-out scenes were inspected in Stages 08–10.
- Robustness on more than one backbone.
- More independent evaluation scenes for inferential statistics.
- A Rule-prior control in the multi-backbone protocol.
