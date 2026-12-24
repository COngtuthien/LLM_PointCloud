**Beneficial and harmful corrections**

| family | dataset | split | protocol | Method | n | beneficial raw (mean) | harmful raw (mean) | net raw (mean) | beneficial voxels (mean) | harmful voxels (mean) | switched voxels (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage11 | Toronto-3D | validation | single-pass | E1 Context Refinement | 1 | 61434 | 163335 | -101901 | 24831 | 38027 | 72553 |
| stage11 | Toronto-3D | validation | single-pass | E2 Uncertainty-Guided | 1 | 40515 | 60233 | -19718 | 17162 | 14846 | 41161 |
| stage11 | Toronto-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | 22955 | 40128 | -17172 | 11895 | 14089 | 36458 |
| stage11 | Toronto-3D | validation | single-pass | LG-CPAR Full Context | 3 | 22253 | 37142 | -14889 | 11652 | 13078 | 34679 |
| stage11 | Toronto-3D | validation | single-pass | LG-CPAR Selective Context | 3 | 22253 | 37142 | -14889 | 11652 | 13078 | 34679 |
| stage11 | Toronto-3D | validation | multipass_r2 | E1 Context Refinement | 1 | 71861 | 173101 | -101240 | 27860 | 40162 | 80765 |
| stage11 | Toronto-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 1 | 42406 | 61818 | -19412 | 17310 | 15896 | 43649 |
| stage11 | Toronto-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | 25011 | 38124 | -13113 | 12721 | 13700 | 36457 |
| stage11 | Toronto-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | 24442 | 37259 | -12817 | 12468 | 13225 | 35511 |
| stage11 | Toronto-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | 24442 | 37259 | -12816 | 12468 | 13225 | 35510 |
| stage11 | Toronto-3D | heldout | single-pass | E1 Context Refinement | 1 | 139187 | 463741 | -324554 | 54475 | 110769 | 187858 |
| stage11 | Toronto-3D | heldout | single-pass | E2 Uncertainty-Guided | 1 | 78220 | 148506 | -70286 | 36025 | 40478 | 94177 |
| stage11 | Toronto-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | 51643 | 88896 | -37254 | 27716 | 32642 | 78779 |
| stage11 | Toronto-3D | heldout | single-pass | LG-CPAR Full Context | 3 | 49952 | 83433 | -33481 | 26916 | 30701 | 75652 |
| stage11 | Toronto-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | 49952 | 83433 | -33481 | 26916 | 30701 | 75652 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E1 Context Refinement | 1 | 151228 | 461345 | -310117 | 62155 | 104737 | 194663 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 1 | 82165 | 142326 | -60161 | 37361 | 38391 | 95081 |
| stage11 | Toronto-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | 54490 | 83497 | -29007 | 29378 | 29381 | 77658 |
| stage11 | Toronto-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | 53634 | 81763 | -28130 | 28718 | 28088 | 75494 |
| stage11 | Toronto-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | 53634 | 81763 | -28130 | 28718 | 28088 | 75494 |
| stage11 | Paris-Lille-3D | validation | single-pass | E1 Context Refinement | 1 | 41262 | 28751 | 12511 | 20171 | 14343 | 46515 |
| stage11 | Paris-Lille-3D | validation | single-pass | E2 Uncertainty-Guided | 1 | 40606 | 27669 | 12937 | 20025 | 13700 | 44538 |
| stage11 | Paris-Lille-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | 39657 | 24666 | 14991 | 19232 | 12050 | 40373 |
| stage11 | Paris-Lille-3D | validation | single-pass | LG-CPAR Full Context | 3 | 42515 | 28382 | 14133 | 20708 | 14334 | 44908 |
| stage11 | Paris-Lille-3D | validation | single-pass | LG-CPAR Selective Context | 3 | 42515 | 28382 | 14133 | 20708 | 14334 | 44908 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E1 Context Refinement | 1 | 35925 | 32209 | 3716 | 18484 | 15806 | 47746 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 1 | 35467 | 31474 | 3993 | 18239 | 15588 | 46125 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | 34642 | 27720 | 6922 | 17787 | 13237 | 41305 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | 37378 | 30891 | 6487 | 19319 | 15199 | 45873 |
| stage11 | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | 37378 | 30891 | 6487 | 19319 | 15199 | 45873 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E1 Context Refinement | 1 | 58711 | 43114 | 15597 | 22587 | 16388 | 49447 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E2 Uncertainty-Guided | 1 | 67803 | 50225 | 17578 | 25938 | 18819 | 55562 |
| stage11 | Paris-Lille-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | 68223 | 42888 | 25335 | 25785 | 16035 | 50794 |
| stage11 | Paris-Lille-3D | heldout | single-pass | LG-CPAR Full Context | 3 | 71328 | 46799 | 24529 | 27124 | 18104 | 55192 |
| stage11 | Paris-Lille-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | 71328 | 46799 | 24529 | 27124 | 18104 | 55192 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E1 Context Refinement | 1 | 56861 | 50653 | 6208 | 22349 | 18341 | 50840 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 1 | 71395 | 56863 | 14532 | 27339 | 20718 | 58815 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | 65032 | 43484 | 21547 | 25089 | 16301 | 51091 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | 68859 | 50266 | 18593 | 26207 | 19020 | 56291 |
| stage11 | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | 68859 | 50266 | 18593 | 26207 | 19020 | 56291 |
| historical | Toronto-3D | validation | single-pass | E1 Context Refinement | 3 | 77149 | 202839 | -125690 | 30137 | 48635 | 94090 |
| historical | Toronto-3D | validation | single-pass | E2 Uncertainty-Guided | 3 | 41547 | 60233 | -18686 | 17375 | 14953 | 41560 |
| historical | Toronto-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | 39137 | 60798 | -21661 | 16799 | 14924 | 39735 |
| historical | Toronto-3D | validation | single-pass | LG-CPAR Full Context | 3 | 39488 | 59800 | -20312 | 16989 | 14773 | 40120 |
| historical | Toronto-3D | validation | single-pass | LG-CPAR Selective Context | 3 | 39488 | 59800 | -20312 | 16989 | 14773 | 40120 |
| historical | Toronto-3D | validation | multipass_r2 | E1 Context Refinement | 3 | 86704 | 218384 | -131679 | 32202 | 52063 | 102698 |
| historical | Toronto-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 3 | 43512 | 61832 | -18320 | 17418 | 15718 | 42813 |
| historical | Toronto-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | 41091 | 62276 | -21184 | 16715 | 15538 | 40875 |
| historical | Toronto-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | 41389 | 61761 | -20372 | 16805 | 15469 | 40938 |
| historical | Toronto-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | 41389 | 61761 | -20372 | 16805 | 15469 | 40938 |
| historical | Toronto-3D | heldout | single-pass | E1 Context Refinement | 3 | 155945 | 482919 | -326973 | 61059 | 119935 | 207570 |
| historical | Toronto-3D | heldout | single-pass | E2 Uncertainty-Guided | 3 | 82582 | 147889 | -65306 | 36041 | 38926 | 92590 |
| historical | Toronto-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | 76853 | 147509 | -70656 | 34219 | 37851 | 88688 |
| historical | Toronto-3D | heldout | single-pass | LG-CPAR Full Context | 3 | 78748 | 146572 | -67825 | 34900 | 37332 | 89310 |
| historical | Toronto-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | 78748 | 146572 | -67825 | 34900 | 37332 | 89310 |
| historical | Toronto-3D | heldout | multipass_r2 | E1 Context Refinement | 3 | 167776 | 483076 | -315300 | 66181 | 114484 | 211892 |
| historical | Toronto-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 3 | 82174 | 144054 | -61879 | 36989 | 37312 | 93527 |
| historical | Toronto-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | 78611 | 143789 | -65179 | 35510 | 35588 | 89147 |
| historical | Toronto-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | 79658 | 143118 | -63460 | 36081 | 35254 | 90085 |
| historical | Toronto-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | 79658 | 143118 | -63460 | 36081 | 35254 | 90085 |
| historical | Paris-Lille-3D | validation | single-pass | E1 Context Refinement | 3 | 39950 | 26805 | 13145 | 19125 | 12889 | 43109 |
| historical | Paris-Lille-3D | validation | single-pass | E2 Uncertainty-Guided | 3 | 40092 | 26495 | 13597 | 19679 | 13063 | 43582 |
| historical | Paris-Lille-3D | validation | single-pass | E3-CPAR Neutral Prior | 3 | 36892 | 22040 | 14853 | 17638 | 10331 | 37837 |
| historical | Paris-Lille-3D | validation | single-pass | LG-CPAR Full Context | 3 | 40796 | 28433 | 12363 | 20056 | 13925 | 45132 |
| historical | Paris-Lille-3D | validation | single-pass | LG-CPAR Selective Context | 3 | 40796 | 28433 | 12363 | 20056 | 13925 | 45132 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E1 Context Refinement | 3 | 33540 | 30293 | 3247 | 17000 | 14435 | 43302 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E2 Uncertainty-Guided | 3 | 34400 | 30094 | 4306 | 17590 | 14785 | 44077 |
| historical | Paris-Lille-3D | validation | multipass_r2 | E3-CPAR Neutral Prior | 3 | 31254 | 25402 | 5853 | 15636 | 11784 | 37922 |
| historical | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Full Context | 3 | 35888 | 31862 | 4026 | 18405 | 15434 | 45855 |
| historical | Paris-Lille-3D | validation | multipass_r2 | LG-CPAR Selective Context | 3 | 35888 | 31862 | 4026 | 18405 | 15434 | 45855 |
| historical | Paris-Lille-3D | heldout | single-pass | E1 Context Refinement | 3 | 62702 | 41563 | 21138 | 23560 | 15349 | 48894 |
| historical | Paris-Lille-3D | heldout | single-pass | E2 Uncertainty-Guided | 3 | 64853 | 47546 | 17307 | 24923 | 18236 | 53107 |
| historical | Paris-Lille-3D | heldout | single-pass | E3-CPAR Neutral Prior | 3 | 57798 | 37376 | 20422 | 21699 | 13786 | 44491 |
| historical | Paris-Lille-3D | heldout | single-pass | LG-CPAR Full Context | 3 | 65907 | 46595 | 19311 | 25183 | 18206 | 53296 |
| historical | Paris-Lille-3D | heldout | single-pass | LG-CPAR Selective Context | 3 | 65907 | 46595 | 19311 | 25183 | 18206 | 53296 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E1 Context Refinement | 3 | 60721 | 47631 | 13090 | 23269 | 16749 | 49357 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E2 Uncertainty-Guided | 3 | 66423 | 53760 | 12663 | 25537 | 20002 | 55775 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | E3-CPAR Neutral Prior | 3 | 59414 | 42296 | 17118 | 22568 | 14927 | 46708 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Full Context | 3 | 66136 | 51554 | 14581 | 24988 | 19436 | 54880 |
| historical | Paris-Lille-3D | heldout | multipass_r2 | LG-CPAR Selective Context | 3 | 66136 | 51554 | 14581 | 24988 | 19436 | 54880 |
