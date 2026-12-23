"""Pre-freeze CODE-PATH check of the Stage 07B analysis on the GPU smoke checkpoints (seed 42 only, 2-3 epochs).

Exercises dynamic_analysis.run_all (Table A/B evaluation, dynamic behaviour, interventions, bootstrap),
dynamic_decision.compute and efficiency end-to-end so that the frozen analysis code is known to run. Smoke models are
untrained: their numbers are meaningless and are NOT used for any architecture, hyperparameter or threshold choice.
Output: outputs/ugl_net/_smoke_stage07b/analysis_dryrun/ (private) + a pass/fail summary for the controller.
"""
from __future__ import annotations

import sys

from src.ugl_net.common import OUT, PROJECT_ROOT, run_dir, save_json
from src.ugl_net.cpar import analysis as an7
from src.ugl_net.cpar import dynamic_analysis as da
from src.ugl_net.cpar import dynamic_decision as dd
from src.ugl_net.cpar.dynamic_trainer import EXPERIMENTS, smoke_dir


def main():
    real = run_dir
    da.run_dir = lambda e, ds, s: smoke_dir(e, ds, s) if e in EXPERIMENTS else real(e, ds, s)
    da.SEEDS = dd.SEEDS = an7.SEEDS = [42]
    da.CK_A = "best_upto_e002.pth"
    da.A = OUT / "_smoke_stage07b" / "analysis_dryrun"
    da.A.mkdir(parents=True, exist_ok=True)
    res = {"purpose": "code-path check on untrained smoke checkpoints; numbers meaningless, not used for decisions"}
    try:
        a = da.run_all()
        res["datasets"] = {ds: sorted(D["runs"]) for ds, D in a["datasets"].items()}
        res["n_runs"] = sum(len(D["runs"]) for D in a["datasets"].values())
        res["interventions_keys"] = {ds: sorted(next(v["interventions"] for k, v in D["runs"].items()
                                                     if "interventions" in v)) for ds, D in a["datasets"].items()}
        d = dd.compute(a, da.cfg())
        res["decision_outcome_on_smoke(meaningless)"] = d["outcome"]
        eff = da.efficiency()
        res["efficiency_methods"] = {ds: [k for k in v if k != "voxels"] for ds, v in eff.items()}
        res["passed"] = res["n_runs"] == 6
    except Exception as e:  # noqa: BLE001
        import traceback
        res["passed"] = False
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-3000:]
    save_json(PROJECT_ROOT / "research_logs/ugl_net_stage07b/S04_analysis_dryrun.json", res)
    print("passed" if res["passed"] else res.get("traceback"))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
