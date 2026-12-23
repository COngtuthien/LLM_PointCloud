"""UGL-Net Stage 05 — Structural + Context refinement (E1) and Selective refinement (E2).

No LLM, no knowledge distillation (E3 is out of scope for this stage). The PointNet++ MSG backbone of the
previous-work baseline is frozen; only the lightweight Context Branch and Top-2 Refinement Head are trained.
"""
