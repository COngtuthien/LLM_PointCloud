"""Stage 06 — offline OpenAI teacher for UGL-Net E3 (training-time only; never imported by inference code).

Modules: payload (strict label-free allowlist), schema (strict Structured Outputs schema), prompts (frozen teacher
instruction), budget (crash-safe cost ledger), openai_client (credential handling, single requests), batch_controller
(Batch API with persisted state), response_validation, teacher_cache, pilot_evaluation.
Paid execution is additionally gated by configs/ugl_net/teacher_authorization.yaml (written by the user, never by code).
"""
