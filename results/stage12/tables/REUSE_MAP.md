**Reuse map of the Stage 12 configurations**

| config | description | alpha | gamma | context | prior bank | Toronto s42 | Toronto s123 | Toronto s2027 | ParisLi s42 | ParisLi s123 | ParisLi s2027 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | LG-CPAR Full | 0.350 | 0.300 | full | llm | reuse | reuse | reuse | reuse | reuse | reuse |
| A1 | w/o LLM Prior | 0.350 | 0.000 | full | neutral | reuse | reuse | reuse | reuse | train | reuse |
| A2 | w/o Adaptive Modulation | 0.000 | 0.300 | full | llm | train | train | train | train | train | train |
| A3 | w/o Re-weighting | 0.000 | 0.000 | full | llm | reuse | train | train | reuse | train | train |
| A4 | w/o Context Branch | 0.000 | 0.000 | none | llm | train | train | train | train | train | train |
| A5 | w/o Selective Refinement | 0.350 | 0.300 | full | llm | reuse | reuse | reuse | reuse | reuse | reuse |
| A6 | w/o Geometric Context | 0.350 | 0.300 | no_geometry | llm | train | train | train | train | train | train |
| A7 | w/o Neighborhood Semantic Context | 0.350 | 0.300 | no_semantic | llm | train | train | train | train | train | train |
| A8 | Shuffled Prior | 0.350 | 0.300 | full | llm_shuffled | train | train | train | train | train | train |
| AL015 | alpha = 0.15 | 0.150 | 0.300 | full | llm | train | train | train | train | train | train |
| AL055 | alpha = 0.55 | 0.550 | 0.300 | full | llm | train | train | train | train | train | train |
| AL075 | alpha = 0.75 | 0.750 | 0.300 | full | llm | train | train | train | train | train | train |
| GA015 | gamma = 0.15 | 0.350 | 0.150 | full | llm | train | train | train | train | train | train |
| GA045 | gamma = 0.45 | 0.350 | 0.450 | full | llm | train | train | train | train | train | train |
| GA060 | gamma = 0.60 | 0.350 | 0.600 | full | llm | train | train | train | train | train | train |
| R0 | Reproduction of A0 (verification only) | 0.350 | 0.300 | full | llm | train | - | - | train | - | - |
