# Directed candidate-pair analysis (Stage 06C)

> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out data; additional API cost USD 0.00.

Population: natural + balanced assessment anchors (prompt-development excluded); B/C are 3-seed means. Categories use the
pre-declared rules in `configs/ugl_net/stage06c.yaml` (n ≥ 10 and ≥ 5 answered required;
otherwise "too sparse"). With 1–2 complementary corrections per dataset, **no pair-level ranking is reliable**.

## Pairs with n ≥ 10
| dataset | pair | n | answered | coverage | GT_in_top2 | teacher_acc_answered | E2_acc_on_answered | B_complementary | C_harmful | net | teacher_E2_agreement | top_evidence | category |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paris-Lille-3D | Ground->Natural | 14 | 10 | 0.714 | 1.000 | 0.900 | 0.967 | 0.333 | 1.000 | -0.667 | 0.867 | RELATIVE_HEIGHT:10, PLANAR_SURFACE:9, NEIGHBOR_SUPPORT:7 | teacher harmful vs E2 |
| Paris-Lille-3D | Ground->Building | 12 | 2 | 0.167 | 1.000 | 0.500 | 1.000 | 0.000 | 1.000 | -1.000 | 0.500 | PLANAR_SURFACE:2, RELATIVE_HEIGHT:2, NEIGHBOR_SUPPORT:1 | too sparse |
| Paris-Lille-3D | Natural->Building | 12 | 7 | 0.583 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | NEIGHBOR_SUPPORT:7, LOCAL_GEOMETRY:6, RELATIVE_HEIGHT:5 | duplicates E2 |
| Toronto-3D | Natural->Building | 19 | 6 | 0.316 | 0.947 | 0.667 | 0.833 | 0.000 | 1.000 | -1.000 | 0.667 | NEIGHBOR_SUPPORT:6, RELATIVE_HEIGHT:4, LOCAL_GEOMETRY:3 | teacher harmful vs E2 |
| Toronto-3D | Building->Natural | 16 | 4 | 0.250 | 1.000 | 0.750 | 1.000 | 0.000 | 1.000 | -1.000 | 0.750 | NEIGHBOR_SUPPORT:4, PLANAR_SURFACE:2, VERTICAL_STRUCTURE:2 | too sparse |
| Toronto-3D | Building->Fence | 10 | 6 | 0.600 | 0.600 | 0.667 | 0.667 | 0.000 | 0.000 | 0.000 | 1.000 | NEIGHBOR_SUPPORT:6, RELATIVE_HEIGHT:5, VERTICAL_STRUCTURE:4 | duplicates E2 |
| Toronto-3D | Fence->Building | 10 | 6 | 0.600 | 0.700 | 0.833 | 1.000 | 0.000 | 1.000 | -1.000 | 0.833 | RELATIVE_HEIGHT:6, NEIGHBOR_SUPPORT:6, VERTICAL_STRUCTURE:4 | teacher harmful vs E2 |

Category counts over all 99 directed pairs: too sparse: 94, teacher harmful vs E2: 3, duplicates E2: 2.

* Promising complementary pairs: **none**.
* Pairs where GPT is harmful vs E2 (n ≥ 10): Paris-Lille-3D Ground->Natural, Toronto-3D Natural->Building, Toronto-3D Fence->Building.
* Pairs where GPT duplicates E2: Paris-Lille-3D Natural->Building, Toronto-3D Building->Fence.
* Geometry/evidence-insufficient (coverage < 30 %): none among n ≥ 10;
  at lower support, Road↔Road_marking anchors are always abstained (see below).

## Road_marking diagnosis (Toronto-3D)
Road_marking is not separable from Road using XYZ-only geometry (no intensity / colour) — the teacher cannot recover
missing sensor measurements. The official eight-class protocol is unchanged; the aggregate numbers excluding these
pairs are reported for diagnosis only.
| role | subset | n | abstention_rate | teacher_acc_answered | E2_acc_on_answered | E2_acc_all | historical_teacher_acc | hybrid0_acc | B | C | net |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_label_balanced | Road_marking pairs | 1 | 1.000 | – | – | 0.667 | 1.000 | 0.667 | 0.000 | 0.000 | 0.000 |
| pilot_label_balanced | excluding Road_marking pairs | 49 | 0.449 | 0.815 | 0.975 | 0.946 | 0.694 | 0.857 | 0.667 | 5.000 | -4.333 |
| pilot_label_balanced | all pairs | 50 | 0.460 | 0.815 | 0.975 | 0.940 | 0.700 | 0.853 | 0.667 | 5.000 | -4.333 |
| pilot_natural | Road_marking pairs | 10 | 0.900 | 0.000 | 1.000 | 0.633 | 0.600 | 0.533 | 0.000 | 1.000 | -1.000 |
| pilot_natural | excluding Road_marking pairs | 160 | 0.519 | 0.727 | 0.835 | 0.750 | 0.556 | 0.698 | 1.333 | 9.667 | -8.333 |
| pilot_natural | all pairs | 170 | 0.541 | 0.718 | 0.838 | 0.743 | 0.559 | 0.688 | 1.333 | 10.667 | -9.333 |
| prompt_development | Road_marking pairs | 2 | 1.000 | – | – | 0.667 | 1.000 | 0.667 | 0.000 | 0.000 | 0.000 |
| prompt_development | excluding Road_marking pairs | 28 | 0.393 | 0.588 | 0.784 | 0.798 | 0.500 | 0.679 | 0.333 | 3.667 | -3.333 |
| prompt_development | all pairs | 30 | 0.433 | 0.588 | 0.784 | 0.789 | 0.533 | 0.678 | 0.333 | 3.667 | -3.333 |

Full tables (natural only, assessment, all roles): `tables/P07_class_pairs.csv`, `tables/P08_road_marking.csv`.
Figures: `figures/F06_pair_complementarity`, `figures/F06b_pair_complementarity_heatmap`.
