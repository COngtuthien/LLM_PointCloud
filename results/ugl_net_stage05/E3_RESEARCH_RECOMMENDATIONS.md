# Evidence-based recommendations for E3 (not implemented in Stage 05)

Decision inputs computed on validation only:

## Toronto-3D
- E2 (5 %) ΔmIoU vs E0: +1.22 ± 0.03 pp (non-LLM matched control).
- Top-2 oracle inside the 5 % selection (theoretical upper bound): mIoU 0.8155; inside 10 %: 0.8626.
- Unrecovered top-2-recoverable errors inside 5 %: 14.03 % of E0 errors.
- Candidate class pairs for teacher queries (inside 5 %): Road->Road_marking, Road_marking->Road, Road->Car, Fence->Building, Natural->Building, Building->Natural

## Paris-Lille-3D
- E2 (5 %) ΔmIoU vs E0: +0.75 ± 0.12 pp (non-LLM matched control).
- Top-2 oracle inside the 5 % selection (theoretical upper bound): mIoU 0.9467; inside 10 %: 0.9549.
- Unrecovered top-2-recoverable errors inside 5 %: 38.49 % of E0 errors.
- Candidate class pairs for teacher queries (inside 5 %): Barrier->Building, Natural->Barrier, Building->Natural, Building->Ground, Natural->Ground, Ground->Building

Recommendations:
1. Use the E2 student, its recorded initial states (initialization_manifest.json) and the same number of optimizer updates as the matched E2 run for the budget-matched E3 comparison; report early-stopped E3 separately.
2. Restrict teacher queries to the selected training voxels of the recommended budget and to the class pairs listed above; ask for Top-2 disambiguation only (the head cannot use other classes).
3. Exclude pairs that are not resolvable from geometric context (e.g. Toronto-3D Road↔Road_marking) or report them separately; a language teacher sees only derived XYZ descriptors.
4. If the oracle headroom inside the budget is small relative to the E2 gain, E3 cannot be expected to add much; state this before spending the API budget (max 5 USD).
5. Review dataset licences (CC BY-NC-ND / CC BY-NC) before sending ANY derived information to an external API.
