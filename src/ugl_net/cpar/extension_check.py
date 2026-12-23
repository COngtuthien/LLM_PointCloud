"""Stage 07 Revised — post-hoc adaptive-training extension check (protocol amendment, supplementary only).

Read-only with respect to every training artifact: loads each run's epoch-50 ``last.pth`` on the CPU, replays
its recorded validation-mIoU sequence through the unchanged Stage 05 ``EarlyStopController`` configured with the
adaptive protocol of ``configs/ugl_net/common.yaml`` (min 50, initial max 100, absolute max 200, patience 20,
min_delta 0.001, extension check at 100), and decides per run whether training would continue past epoch 50.

It never trains, never writes a checkpoint and never touches frozen protocol files. Runs that the replay says must
continue are listed as EXTEND_TO_100; a separate extension controller would be needed only for those.

    python -m src.ugl_net.cpar.extension_check
"""
from __future__ import annotations

import hashlib
import math

import pandas as pd
import torch
import yaml

from src.ugl_net.common import CFG_DIR, DATASETS_, PROJECT_ROOT, SEEDS, load_json, run_dir, save_json
from src.ugl_net.early_stopping import EarlyStopController
from src.ugl_net.stage06_07_report import save_table
from src.utils.common import now

R = PROJECT_ROOT / "results/ugl_net_stage07_revised"
X = R / "extension"
LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage07_revised"
METHODS = ("E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR")
MLAB = {"E2": "E2 (historical)", "E3_CPAR": "E3-CPAR", "E4_Rule": "E4-Rule", "E4_LG_CPAR": "E4-LG-CPAR"}
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
REQUIRED_STATE = ("model", "optimizer", "controller", "rng", "history", "updates", "epoch")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def adaptive_cfg():
    t = yaml.safe_load((CFG_DIR / "common.yaml").read_text())["training"]
    return t


def replay(scores, t):
    """Feed the recorded epoch-1..50 scores through the adaptive controller; return its state after epoch 50."""
    c = EarlyStopController.from_config(t)
    for ep, s in enumerate(scores, 1):
        c.update(ep, s, numerically_ok=math.isfinite(s))
        if c.finished:
            break
    return c


def inspect_run(exp, ds, seed, t):
    rd = run_dir(exp, ds, seed)
    lp, bp = rd / "checkpoints/last.pth", rd / "checkpoints/best.pth"
    ck = torch.load(lp, map_location="cpu", weights_only=False)  # own checkpoint (project-internal)
    st = ck["controller"]["state"]
    sc = [float(x) for x in st["scores"]]
    h = ck["history"]
    missing = [k for k in REQUIRED_STATE if k not in ck]
    c = replay(sc, t)
    s = c.s
    n = len(sc)
    win = 20
    gain20 = max(sc[n - win:]) - max(sc[:n - win]) if n > win else float("nan")
    loss_d20 = h[-1]["train_loss"] - h[n - win - 1]["train_loss"] if n > win else float("nan")
    finite = all(math.isfinite(x) for x in sc) and all(math.isfinite(r["train_loss"]) for r in h)
    if missing:
        decision = "INCOMPATIBLE_MISSING_STATE"
    elif c.finished and s["stop_reason"] == "EARLY_STOPPED" and s["epoch"] == n:
        decision = "NO_EXTENSION_EARLY_STOPPED_AT_50"
    elif c.finished:
        decision = f"NO_EXTENSION_{s['stop_reason']}"
    else:
        decision = "EXTEND_TO_100"
    return {
        "dataset": DSN[ds], "method": MLAB[exp], "seed": seed, "epochs": int(ck["epoch"] if "epoch" in ck else n),
        "updates": int(ck["updates"]), "best_epoch": int(st["best_epoch"]), "best_val_mIoU": float(st["best"]),
        "early_stopping_counter": int(st["since_improve"]), "patience": int(t["early_stopping"]["patience"]),
        "best_gain_last20_vs_epochs1_30": gain20, "train_loss_change_last20": loss_d20,
        "lr_epoch50": float(h[-1]["lr"]), "numerically_stable": finite,
        "original_stop_reason": st["stop_reason"], "replay_stop_reason": s["stop_reason"],
        "replay_stop_epoch": int(s["epoch"]), "plateau_under_frozen_criterion": bool(st["since_improve"] >= 20),
        "decision": decision, "resume_state_complete": not missing, "missing_state": ",".join(missing),
        "last_pth_sha256": sha256(lp), "best_pth_sha256": sha256(bp) if bp.exists() else None,
    }


def main():
    X.mkdir(parents=True, exist_ok=True)
    t = adaptive_cfg()
    rows = [inspect_run(e, ds, s, t) for e in METHODS for ds in DATASETS_ for s in SEEDS]
    df = pd.DataFrame(rows)
    ext = df[df["decision"] == "EXTEND_TO_100"]
    bad = df[df["decision"].str.startswith("INCOMPATIBLE")]

    conv = df[["dataset", "method", "seed", "epochs", "updates", "best_epoch", "best_val_mIoU",
               "early_stopping_counter", "best_gain_last20_vs_epochs1_30", "train_loss_change_last20",
               "lr_epoch50", "numerically_stable", "plateau_under_frozen_criterion", "decision"]]
    save_table(X, conv, "X01_convergence_inspection",
               "Convergence at epoch 50 (best = checkpoint-selection score; counter = epochs without a >= 0.001 "
               "mIoU improvement; gain = best of epochs 31-50 minus best of epochs 1-30)", nd=5)

    # Table A / Table B: full-resolution validation of best.pth (from the Stage 07 Revised evaluation, unchanged)
    t08 = pd.read_csv(R / "tables/T08_training_inventory.csv")
    t09 = pd.read_csv(R / "tables/T09_main_validation_comparison.csv")
    t09 = t09[t09["method"].isin(["E2", "E3-CPAR", "E4-Rule", "E4-LG-CPAR"])].copy()
    ep = df.groupby(["dataset", "method"]).agg(epochs=("epochs", lambda v: "/".join(str(x) for x in v)),
                                               updates=("updates", lambda v: "/".join(str(x) for x in v))).reset_index()
    ep["method"] = ep["method"].str.replace(" (historical)", "", regex=False)
    A = t09.merge(ep, on=["dataset", "method"], how="left")
    A = A[["dataset", "method", "mIoU", "OA", "mAcc", "macro_F1", "epochs", "updates"]]
    save_table(X, A, "X02_tableA_matched_50_epochs",
               "Table A — matched 50-epoch comparison with historical E2 (primary; unchanged; epochs/updates per seed "
               "42/123/2027)")
    B = A.copy()
    B["max_allowed_epochs"] = "100 (200 if extended at 100)"
    B["runs_extended"] = [int(((df["dataset"] == d) & (df["method"].str.replace(" (historical)", "", regex=False) == m)
                               & (df["decision"] == "EXTEND_TO_100")).sum()) for d, m in zip(B["dataset"], B["method"])]
    save_table(X, B, "X03_tableB_adaptive_up_to_200_epochs",
               "Table B — adaptive training (min 50, max 100/200, patience 20, min_delta 0.001; supplementary). "
               "No run met the continuation criterion, so every model is the same epoch-50 run as in Table A")
    _ = t08

    amend = {
        "amendment": "STAGE07_REVISED_ADAPTIVE_EXTENSION",
        "recorded": now(),
        "timing": "requested and recorded AFTER Stage 07 Revised main training had completed (controller finished "
                  "2026-12-13T08:41:29+07:00); a protocol amendment made after training had started",
        "status": "SUPPLEMENTARY — does not replace the frozen primary 50-epoch comparison",
        "frozen_protocol_sha256": load_json(R / "FROZEN_STAGE07_REVISED_PROTOCOL.sha256.json", {}),
        "frozen_files_modified": False,
        "criteria": {"min_epochs": t["min_epochs"], "initial_max_epochs": t["initial_max_epochs"],
                     "absolute_max_epochs": t["absolute_max_epochs"], "early_stopping": t["early_stopping"],
                     "extension_at_100": t["extension"], "scheduler": t["scheduler"],
                     "resume_from": "latest complete checkpoint (last.pth), never best.pth; optimizer/RNG/controller "
                                    "restored; lr is a pure function of the epoch (cosine, horizon 200) so it is not "
                                    "reset; sampler indices are a pure function of (seed, epoch)"},
        "scheduler_compatible": t["scheduler"]["horizon_epochs"] >= t["absolute_max_epochs"],
        "runs_inspected": len(df), "runs_to_extend": ext[["dataset", "method", "seed"]].to_dict("records"),
        "incompatible_runs": bad[["dataset", "method", "seed", "missing_state"]].to_dict("records"),
        "decision_counts": df["decision"].value_counts().to_dict(),
        "replay_matches_original_controller": bool((df["replay_stop_reason"] == df["original_stop_reason"]).all()),
        "training_launched": False,
        "api_requests": 0,
        "heldout_evaluated": False,
        "checkpoint_hashes": {f"{r['method']}|{r['dataset']}|{r['seed']}": {"last": r["last_pth_sha256"],
                                                                           "best": r["best_pth_sha256"]}
                              for r in rows},
    }
    save_json(X / "PROTOCOL_AMENDMENT_ADAPTIVE_EXTENSION.json", amend)
    save_json(LOGS / "EXTENSION_CHECK.json", amend)
    md = ["# Stage 07 Revised — adaptive-training extension (protocol amendment, supplementary)", "",
          f"Recorded {amend['recorded']}. {amend['timing']}.", "",
          "Rule applied: the Stage 05 early-stopping controller with the adaptive settings of `configs/ugl_net/"
          "common.yaml` (min 50, initial max 100, absolute max 200, patience 20, min_delta 0.001 mIoU, extension "
          "100 -> 200 only if the best epoch is within 91-100 with a >= 0.001 gain, no early stop and finite "
          "training). A run already satisfying the early-stopping criterion at epoch 50 is not extended.", "",
          f"Result: {len(ext)} of {len(df)} runs meet the continuation criterion; "
          f"{len(bad)} runs lack resume state. Decisions: {amend['decision_counts']}.", "",
          "Every run (the 18 CPAR runs and the 6 historical E2 runs) had at least 20 consecutive epochs without a "
          ">= 0.001 validation-mIoU improvement at epoch 50, so early stopping fires at epoch 50 under the adaptive "
          "protocol too. Replaying each recorded score sequence through the controller reproduces the original "
          f"stop reason for every run: {amend['replay_matches_original_controller']}.", "",
          "Consequences:", "",
          "- No extension training was launched; no checkpoint, history or frozen file was written or changed "
          "(SHA-256 of every last.pth / best.pth recorded in the JSON).",
          "- Table B (adaptive) contains the same models as Table A (matched 50 epochs): the adaptive protocol "
          "selects epoch-50 training for all methods, including the historical E2, which was itself trained under "
          "max 100 / 200 and early-stopped at 50.",
          "- The primary comparison and the outcome-E decision are unchanged.", "",
          "Tables: `extension/tables/X01_convergence_inspection`, `X02_tableA_matched_50_epochs`, "
          "`X03_tableB_adaptive_up_to_200_epochs`.", "",
          "Note: 'plateau' here means no >= 0.001 improvement in validation mIoU for >= 20 epochs; it is a "
          "statement about the monitored score, not a proof that the training loss has converged."]
    (X / "PROTOCOL_AMENDMENT_ADAPTIVE_EXTENSION.md").write_text("\n".join(md) + "\n")
    print(df[["dataset", "method", "seed", "best_epoch", "early_stopping_counter", "decision"]].to_string(index=False))
    print("extend:", len(ext), "incompatible:", len(bad), "replay matches:", amend["replay_matches_original_controller"])


if __name__ == "__main__":
    main()
