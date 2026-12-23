# Stage 11 - Analysis of the 16 verification FAILs

_Generated 2026-12-23T10:42:34+07:00._

All failures are in one check of src/stage11/verify.py: `cached features/logits top-1 == BASE prediction`.
It compares the extraction cache with the stored BASE predictions.
The check required exact equality (agreement == 1.0).

| backbone | dataset | seed | split | top1_agreement | mismatched_voxels_approx | classification |
|---|---|---|---|---|---|---|
| PointNet++ MSG | Toronto-3D | seed123 | validation | 0.9772126144455747 | 42784 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Toronto-3D | seed123 | heldout | 0.9813327868459484 | 79430 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Toronto-3D | seed2027 | validation | 0.9772749303606334 | 42667 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Toronto-3D | seed2027 | heldout | 0.9812235050365988 | 79895 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Paris-Lille-3D | seed123 | validation | 0.9894370929159536 | 48339 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Paris-Lille-3D | seed123 | heldout | 0.9890678119469369 | 60770 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Paris-Lille-3D | seed2027 | validation | 0.9881423779968826 | 54264 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| PointNet++ MSG | Paris-Lille-3D | seed2027 | heldout | 0.9885090596663245 | 63876 | EXPECTED PROTOCOL DIFFERENCE: the PointNet++ cache (and the matched E0 reference of every PointNet++ head) uses the frozen Stage 03 multipass_r2 protocol, while BASE is the single-pass coverage inference of the original backbone; the check wrongly required equality |
| RandLA-Net | Toronto-3D | seed42 | validation | 0.9999989347706828 | 2 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| RandLA-Net | Toronto-3D | seed2027 | validation | 0.9999994673853414 | 1 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Toronto-3D | seed42 | validation | 0.9999659126618483 | 64 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Toronto-3D | seed123 | validation | 0.9999440754608449 | 105 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Toronto-3D | seed2027 | validation | 0.9999494016074311 | 95 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Paris-Lille-3D | seed42 | validation | 0.9999425299538033 | 263 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Paris-Lille-3D | seed123 | validation | 0.9999667853725402 | 152 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |
| KPConv | Paris-Lille-3D | seed2027 | validation | 0.9999626335441079 | 171 | NUMERICAL NON-DETERMINISM: <= 0.006 % of voxels (GPU scatter/atomic accumulation order in the coverage pass); the matched reference of every head is the top-1 of the SAME cached logits, so all paired deltas are internally consistent |

## Classification

- **8 x PointNet++ MSG, seeds 123 and 2027: expected protocol difference.**
  - For PointNet++ the cache is produced by the frozen Stage 03 `multipass_r2` protocol (src/stage11/backbones.py).
    This is the canonical E0 of LG-CPAR.
  - BASE is the single-pass coverage inference of the original backbone (src/stage11/evaluate.py run_base).
  - A 1-2 % top-1 disagreement between the two protocols is expected. Historically, seed 42 shows the same gap:
    original PointNet++ 66.98 % vs E0 68.05 % held-out mIoU on Toronto.
  - The seed-42 cache was instead verified bit-for-bit against the historical caches, which is why it has no row here.
  - The interface table text 'top-1 of the cached logits == stored BASE (R2 for PointNet++) prediction, verified'
    is therefore inaccurate for PointNet++ seeds 123/2027 and slightly inaccurate for KPConv / RandLA-Net.
    Read it together with this analysis.
- **8 x KPConv / RandLA-Net: numerical non-determinism.**
  - Agreement ≥ 0.99994 (at most 263 voxels).
  - Validation split only, plus RandLA-Net seed 42.
  - Consistent with non-deterministic GPU accumulation order in the coverage pass.

## Consequences

- Every refinement head is evaluated against the top-1 of the same cached logits (HEVAL 'matched unrefined
  reference'), so every paired delta (LG − baseline, LG − Neutral) is internally consistent.
- For PointNet++, the 11C 'Original' column is the multipass_r2 E0 reference, not the single-pass 11B number.
  Example: Toronto 68.35 ± 0.62 vs 67.47 ± 0.90.
  The two must not be mixed; the reports keep them in separate tables.
- No result was re-computed or changed, and the verifier was not relaxed.
- The pre-declared completion rule ('0 FAIL') is therefore not met, and the status remains
  **STAGE11_PARTIAL_COMPLETE** as computed. Accepting these explained deviations is a decision for the research owner.
