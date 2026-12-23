# GPT Knowledge Bank

Each request contained only: the taxonomy-local class names and generic definitions, the 10 feature-group definitions, the XYZ-only sensing assumption, the 0–4 rating scale and the JSON schema (store=false, Batch API). No point samples, descriptors, labels, statistics, coordinates, predictions, validation results or dataset names.

| dataset | pairs | from_first_generation | from_retry | regenerated_after_review | neutral_fallback | fallback_fraction | review_consistent | review_minor | review_major | review_unavailable | incomplete_bank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toronto-3D | 28 | 27 | 0 | 1 | 0 | 0.0000 | 26 | 1 | 1 | 0 | False |
| Paris-Lille-3D | 36 | 36 | 0 | 0 | 0 | 0.0000 | 34 | 2 | 0 | 0 | False |


Connectivity test: {"status": "VALID", "reason": null, "usage": {"input_tokens": 1560, "cached_input_tokens": 0, "output_tokens": 538, "reasoning_tokens": 74}, "model": "gpt-6.1-terra", "qc": {"strong_rating_reason_mentions_unobservable_modality": [], "dataset_specific_wording": [], "all_ratings_equal": false}}

Frozen banks: {"neutral|Toronto3D": "ebb181ff3e88e5d6159004071815acb5463ba1013d217900a16977204a798d0c", "neutral|ParisLille3D": "14af8c037ef912c4c4da84ff4500afa2091c5b9f22021a85a054e6055421f146", "rule|Toronto3D": "e00024f627cb16832137a14d7a6ee203d82b4a885aea30de52daca240030b21a", "rule|ParisLille3D": "9c05c51dcb71b3f9c0bf1a5eeab2f4ef4f1b36184b713f4725eac1315eff5b79", "llm|Toronto3D": "d9fceb060fc871569615d1d580a865d8cd85e0bcd3bd4715a7a24f4ad10c7dfc", "llm|ParisLille3D": "ad68625f5b972eeb813c02b676c9d676edccaa8cf3e8a24cd4140a9920c84223"}
