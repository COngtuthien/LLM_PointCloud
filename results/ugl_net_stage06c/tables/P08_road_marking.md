**P08_road_marking**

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
