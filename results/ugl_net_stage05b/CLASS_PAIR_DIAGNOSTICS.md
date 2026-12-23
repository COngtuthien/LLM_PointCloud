# Stage 05B — Directed class-pair diagnostics

Directed E0 candidate pair = (top-1 → top-2) of the frozen backbone. Population: the scene-wise 5 % gate of the full validation split (descriptive; assessment-subset values in the CSV). Counts are labelled raw points, mean of 3 seeds. Pairs with < 2000 raw points are flagged low-count and not ranked. 'pair-only ΔmIoU' applies only that pair's switches to E0. Table C09, figure BF08.

## Toronto-3D

**Largest remaining top-2-recoverable errors after E2 (original), inside the gate:**

- Road_marking->Road — 18,746 raw points left unswitched of 31,575 top-2-correct; E2 switch precision 0.91
- Road->Road_marking — 7,316 raw points left unswitched of 24,617 top-2-correct; E2 switch precision 0.25
- Car->Road — 3,564 raw points left unswitched of 5,214 top-2-correct; E2 switch precision 0.93
- Building->Fence — 1,392 raw points left unswitched of 1,482 top-2-correct; E2 switch precision 0.28
- Natural->Building — 996 raw points left unswitched of 2,517 top-2-correct; E2 switch precision 0.55
- Building->Natural — 770 raw points left unswitched of 3,910 top-2-correct; E2 switch precision 0.79

**Most harmful corrections (E2 original):**

- Road->Road_marking — corrupted 51,310, corrected 17,301, net -34,010
- Road->Car — corrupted 3,475, corrected 61, net -3,414
- Fence->Building — corrupted 1,936, corrected 3,525, net +1,589
- Road_marking->Road — corrupted 1,299, corrected 12,829, net +11,530
- Natural->Building — corrupted 966, corrected 1,521, net +555
- Building->Natural — corrupted 704, corrected 3,140, net +2,436

**Most beneficial (net) pairs:**

- Road_marking->Road — net +11,530, precision 0.91
- Building->Natural — net +2,436, precision 0.79
- Fence->Building — net +1,589, precision 0.60
- Car->Road — net +1,547, precision 0.93
- Natural->Building — net +555, precision 0.55

**Top-2-recoverable errors OUTSIDE the 5 % gate (not reachable by a 5 % gate at all):**

- Road->Road_marking — 84,530
- Road_marking->Road — 21,294
- Building->Natural — 8,419
- Natural->Building — 6,859
- Car->Road — 6,598

## Paris-Lille-3D

**Largest remaining top-2-recoverable errors after E2 (original), inside the gate:**

- Building->Barrier — 18,723 raw points left unswitched of 19,378 top-2-correct; E2 switch precision 0.54
- Barrier->Natural — 8,110 raw points left unswitched of 11,461 top-2-correct; E2 switch precision 0.74
- Ground->Building — 5,948 raw points left unswitched of 11,845 top-2-correct; E2 switch precision 0.64
- Natural->Building — 5,661 raw points left unswitched of 8,182 top-2-correct; E2 switch precision 0.65
- Ground->Natural — 3,947 raw points left unswitched of 6,255 top-2-correct; E2 switch precision 0.66
- Barrier->Ground — 3,052 raw points left unswitched of 6,954 top-2-correct; E2 switch precision 0.77

**Most harmful corrections (E2 original):**

- Barrier->Building — corrupted 10,625, corrected 3,837, net -6,788
- Natural->Barrier — corrupted 4,948, corrected 2,310, net -2,638
- Ground->Building — corrupted 2,966, corrected 5,897, net +2,931
- Natural->Ground — corrupted 1,268, corrected 598, net -670
- Natural->Building — corrupted 1,242, corrected 2,521, net +1,280
- Building->Ground — corrupted 1,092, corrected 1,355, net +262

**Most beneficial (net) pairs:**

- Barrier->Ground — net +3,321, precision 0.77
- Ground->Building — net +2,931, precision 0.64
- Barrier->Natural — net +2,415, precision 0.74
- Ground->Natural — net +1,354, precision 0.66
- Natural->Building — net +1,280, precision 0.65

**Top-2-recoverable errors OUTSIDE the 5 % gate (not reachable by a 5 % gate at all):**

- Building->Barrier — 25,496
- Ground->Building — 6,948
- Ground->Natural — 5,283
- Barrier->Natural — 1,785
- Natural->Ground — 1,596

Previously suggested pairs were re-ranked on measured counts: on Toronto-3D, Road→Road_marking dominates both the remaining recoverable errors and the harmful corrections; Fence→Building is net-positive; Road→Car is net-harmful; pole / utility-line pairs are low-count inside the gate. On Paris-Lille-3D, Barrier→Building and Natural→Barrier are the main harmful pairs while Barrier→Natural, Barrier→Ground and Ground→Building are net-positive; Bollard / Trash_can pairs are low-count (conclusions about them are weak).
