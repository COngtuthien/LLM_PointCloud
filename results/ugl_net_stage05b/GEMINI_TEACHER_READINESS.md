# Stage 05B — Gemini teacher readiness (NO API CALL WAS MADE)

Future teacher (to be verified before use): Gemini 3.5 Flash-Lite (availability and terms to be verified); maximum budget 5 USD. In Stage 05B no API key was requested, no LLM was called and no dataset-derived payload left the server.

## Local candidate manifests (private, remote HDD only)
- `outputs/ugl_net/stage05b/teacher_candidates/<dataset>/payload_candidates.jsonl` — label-free payloads (schema below); `evaluation_manifest_PRIVATE.jsonl` — ground truth and location, kept separate and never to be sent; `generation_pool.npz` — teacher-generation anchors (ids only).
- Source: TRAINING split only, scene-wise 10 % lowest-margin labelled voxels (the E2 training pool). Backbone predictions there are in-sample, so any pilot is an in-sample teacher diagnostic, not evidence of generalisation.
- Spatial roles by 20 m tiles: prompt development 10 %, frozen pilot assessment 20 %, teacher generation 70 %; anchors ≥ 1 m inside their tile; at most one anchor per (scene, 5 m cell, directed pair) cluster and one per 5 m cell in the pilot. Teacher responses on pilot-assessment anchors must never enter a distillation cache.

| Dataset | Role | Subset | Samples | Pairs | Labels used for selection | Median margin | top-1 correct | top-2 correct | outside top-2 |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| Toronto-3D | pilot_assessment | pilot_label_balanced | 50 | 21 | YES (diagnostic only) | 0.040 | 0.50 | 0.50 | 0.00 |
| Toronto-3D | pilot_assessment | pilot_natural | 170 | 41 | no | 0.047 | 0.47 | 0.31 | 0.22 |
| Toronto-3D | prompt_development | prompt_development | 30 | 28 | no | 0.019 | 0.50 | 0.37 | 0.13 |
| Paris-Lille-3D | pilot_assessment | pilot_label_balanced | 50 | 20 | YES (diagnostic only) | 0.043 | 0.50 | 0.50 | 0.00 |
| Paris-Lille-3D | pilot_assessment | pilot_natural | 167 | 58 | no | 0.426 | 0.74 | 0.17 | 0.09 |
| Paris-Lille-3D | prompt_development | prompt_development | 30 | 30 | no | 0.217 | 0.73 | 0.17 | 0.10 |

Total pilot inventory: 497 samples (target ≈ 500; the label-free sampler could not fill every pair quota without violating the one-anchor-per-5 m-cell rule). The label composition columns are for planning only and are not part of any payload. The label-balanced subset is NOT an unbiased estimate of anything; the natural subset follows the label-free sampling rule.

Generation pool anchors: Toronto-3D 8,214, Paris-Lille-3D 7,997.

## Payload schema (label-free)

```json
{
 "sample_id": "anonymous id (salted hash; salt kept privately)",
 "class_vocabulary": "class names of the dataset benchmark",
 "candidates": {
  "top1": "class",
  "top2": "class"
 },
 "probabilities": {
  "top1": "p",
  "top2": "p",
  "top3_class": "class",
  "top3": "p"
 },
 "margin": "p_top1 - p_top2",
 "normalised_entropy": "entropy / ln C",
 "local_geometry": "k16/k32 covariance shape descriptors (linearity, planarity, scattering, verticality, omnivariance, eigenentropy, principal_vertical, extent std in m, neighbourhood radius in m)",
 "relative_height_m": "height above local / column minima and below maxima (no absolute coordinates)",
 "local_density": "voxels in the 2 m column, k32 radius",
 "neighbour_predicted_classes_k32": "mean neighbour probability per class (>= 0.01), from frozen predictions",
 "candidate_support": "fraction / mean probability of neighbours supporting top-1 and top-2",
 "neighbour_context": "k16 mean neighbour margin, k32 normalised entropy of the mean distribution"
}
```
Forbidden keys (checked for every payload and in tests): answer, coordinates, correct, file, ground_truth, gt, is_correct, label, labels, outside_top2, path, role, scene, selection_used_labels, server, sub_index, subset_type, target, top1_correct, top2_correct, true_class, user, voxel, voxel_index, x, xyz, y, z.
Payload size: Toronto-3D 250 payloads, mean 1467 characters (≈ 367 tokens at ~4 characters/token, before any prompt text), Paris-Lille-3D 247 payloads, mean 1452 characters (≈ 363 tokens at ~4 characters/token, before any prompt text). Pricing must be taken from the provider's current price list at the time of use; no cost is asserted here.

## Recommended pilot emphasis
- Prioritise directed pairs with large remaining recoverable errors and geometric separability: Toronto-3D: Car->Road, Building->Fence; Paris-Lille-3D: Building->Barrier, Barrier->Natural, Ground->Building, Natural->Building.
- Keep originally-correct cases (natural subset: about half or more are top-1 correct) so that harmful corrections by the teacher can be measured.
- **Deprioritise Road ↔ Road_marking**: painted markings are flat on the road surface; with XYZ only, there is no geometric evidence for an LLM to reason from, and no LLM can reconstruct the missing intensity/RGB.
- Treat Bollard / Trash_can / Pedestrian results as anecdotal (very few recoverable training errors).

## Dataset licence and API checklist (no legal conclusion is drawn)

| Item | Toronto-3D (CC BY-NC 4.0) | Paris-Lille-3D (CC BY-NC-ND 3.0 FR) |
|---|---|---|
| Dataset usage terms | non-commercial research use with attribution | non-commercial, attribution, no derivatives |
| External processing by a third-party API provider | not explicitly addressed — to verify | not explicitly addressed — to verify |
| Transfer of derived features (no coordinates) | removal of XYZ does not by itself settle the question | ND clause: derived descriptors may count as adaptations — to verify |
| Use of teacher responses for distillation | to verify | to verify (responses derived from the data) |
| Provider data handling (retention, training on inputs) | check current Gemini API terms for the tier used; avoid tiers that may use inputs for product improvement unless permitted | same |
| Publication of derived artifacts | aggregate metrics only (existing practice) | aggregate metrics only; no renders / coordinates |
| **Status** | **EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED** | **EXTERNAL_API_PERMISSION_NOT_YET_VERIFIED** |

**Blockers before any Gemini call:** (1) dataset permission for external processing (both datasets; especially the Paris-Lille-3D No-Derivatives clause), (2) verification of the current model availability, price and data-use terms of the chosen API tier, (3) explicit user authorisation of Stage 06 and of the 5 USD budget, (4) the in-sample limitation of the training cache (see DISTRIBUTION_SHIFT_REPORT.md).
