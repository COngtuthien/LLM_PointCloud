# Rule Knowledge Bank (deterministic rule-based control)

Written by the AI agent from coarse per-class geometric archetypes (configs/ugl_net/rule_prior.yaml); no dedicated LLM-generated pair-prior responses and no data statistics. Rating = 1 + min(|Δ archetype|, 3) per group; semantic context 3 if the classes' typical zones differ else 1; candidate support constant 2; Road–Road_marking (XYZ-indistinguishable paint) all 2 (neutral).

| dataset | bank | pairs | fallback_pairs | non_zero_prior_vectors | mean_rating | mean_abs_prior | content_sha256 |
|---|---|---|---|---|---|---|---|
| Toronto-3D | neutral | 28 | 0 | 0 | 2.0000 | 0.0000 | ebb181ff3e88e5d6 |
| Toronto-3D | rule | 28 | 0 | 27 | 2.6357 | 0.3739 | e00024f627cb1683 |
| Toronto-3D | llm | 28 | 0 | 28 | 2.3036 | 0.3968 | d9fceb060fc87156 |
| Paris-Lille-3D | neutral | 36 | 0 | 0 | 2.0000 | 0.0000 | 14af8c037ef912c4 |
| Paris-Lille-3D | rule | 36 | 0 | 36 | 2.3278 | 0.3329 | 9c05c51dcb71b3f9 |
| Paris-Lille-3D | llm | 36 | 0 | 36 | 2.2028 | 0.3592 | ad68625f5b972eeb |


Frozen before any Stage 07 Revised API request at 2026-12-13T06:51:10+07:00 (private commit b2db547de4eb).
