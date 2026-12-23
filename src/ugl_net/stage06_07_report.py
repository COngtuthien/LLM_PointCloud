"""Stage 06/07 reports, tables, status files. Only executed results are reported; every part that did not run is
marked NOT RUN with its reason (no placeholder numbers, no placeholder figures)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.ugl_net.common import DATASETS_, OUT, PROJECT_ROOT, SEEDS, load_json, run_dir, save_json
from src.ugl_net.stage05b_report import md_table, tex_table
from src.utils.common import now

LOGS = PROJECT_ROOT / "research_logs/ugl_net_stage06_07"
R6, R7 = PROJECT_ROOT / "results/ugl_net_stage06", PROJECT_ROOT / "results/ugl_net_stage07"
T = OUT / "llm_teacher_openai"
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
METHODS = ["E0", "E1", "E2", "E2_Smooth", "E3"]


def save_table(root, df, name, caption, nd=4):
    t = root / "tables"
    t.mkdir(parents=True, exist_ok=True)
    df.to_csv(t / f"{name}.csv", index=False)
    (t / f"{name}.md").write_text(f"**{name}** — {caption}\n\n" + md_table(df, nd) + "\n")
    (t / f"{name}.tex").write_text(tex_table(df, caption, name, nd) + "\n")
    return df


def gather():
    g = {"status": load_json(LOGS / "EXECUTION_STATUS.json", {}),
         "s02": load_json(LOGS / "S02_authorization_and_api_readiness.json", {}),
         "s05": load_json(LOGS / "S05_manifests.json", {}),
         "ledger": load_json(LOGS / "BUDGET_LEDGER.json", {"summary": {}, "entries": []}),
         "smoke": {ds: load_json(OUT / "smoke/stage07" / ds / "smoke_report.json", None) for ds in DATASETS_},
         "selfcheck": load_json(R7 / "tables/S7_E2_reproduction_selfcheck.json", None),
         "preflight": load_json(T / "preflight/preflight.json", None),
         "frozen": load_json(T / "manifests/FROZEN_TEACHER_CONFIG.json", None),
         "dev": {ds: load_json(T / "prompt_development" / ds / "state.json", {}).get("summary") for ds in DATASETS_},
         "pilot": {ds: load_json(T / "pilot" / ds / "pilot_evaluation.json", None) for ds in DATASETS_},
         "cache": {ds: load_json(T / "cache" / ds / "cache_summary.json", None) for ds in DATASETS_}}
    g["runs"] = {f"{e}_{ds}_seed{s}": load_json(run_dir(e, ds, s) / "status.json", None)
                 for e in ("E3", "E2_Smooth") for ds in DATASETS_ for s in SEEDS}
    g["n_completed"] = sum(1 for v in g["runs"].values() if v and v.get("status") == "COMPLETED")
    return g


# ============================================================================ Stage 06 tables
def cost_table(g):
    rows = {}
    for e in g["ledger"].get("entries", []):
        k = e.get("kind") or "?"
        r = rows.setdefault(k, {"phase": k, "ledger_entries": 0, "requests": 0, "input_tokens": 0, "output_tokens": 0,
                                "reasoning_tokens": 0, "reconciled_usd": 0.0, "unresolved": 0})
        r["ledger_entries"] += 1
        r["requests"] += int(e.get("n_requests") or 1)
        for t in ("input_tokens", "output_tokens", "reasoning_tokens"):
            r[t] += int(e.get(t) or 0)
        r["reconciled_usd"] += float(e.get("actual_usd") or 0)
        r["unresolved"] += int(e.get("status") in ("RESERVED", "SUBMITTED", "AMBIGUOUS"))
    df = pd.DataFrame(list(rows.values()))
    if len(df):
        tot = df.sum(numeric_only=True)
        df = pd.concat([df, pd.DataFrame([{"phase": "TOTAL", **tot.to_dict()}])], ignore_index=True)
    return df


def pilot_tables(g):
    rows, crit = [], []
    for ds in DATASETS_:
        ev = g["pilot"].get(ds)
        if not ev:
            continue
        for sub in ("pilot_natural", "pilot_label_balanced"):
            e = ev[sub]
            for meth, key in (("teacher (GPT-6.1 Terra)", "teacher"), ("E0 (keep Top-1)", "E0"),
                              ("E2 conditional (3-seed mean)", "E2_conditional"),
                              ("E2 5 % gate (3-seed mean)", "E2_gated5"),
                              ("probability-only, matched count", "prob_only_matched_count")):
                m = e[key]
                rows.append({"dataset": DSN[ds], "population": sub.replace("pilot_", ""), "rule": meth, "n": e["n"],
                             "accuracy": m["accuracy"], "switched": m["switched"], "beneficial": m["beneficial"],
                             "harmful": m["harmful"], "net": m["net_corrected"], "HCR": m["HCR"]})
        a = ev["acceptance"]
        crit.append({"dataset": DSN[ds], "decision": a["decision"], **{k: bool(v) for k, v in a["criteria"].items()},
                     "teacher_minus_E2_acc_pp": a["teacher_minus_E2_accuracy_pp"],
                     "teacher_minus_E2_HCR_pp": a["teacher_minus_E2_HCR_pp"],
                     "recoverable_anchors": a["recoverable_anchors_natural"]})
    return pd.DataFrame(rows), pd.DataFrame(crit)


def quality_table(g):
    rows = []
    for ds in DATASETS_:
        ev = g["pilot"].get(ds)
        if not ev:
            continue
        for sub in ("pilot_natural", "pilot_label_balanced"):
            e = ev[sub]
            d = e["paired_acc_diff_teacher_minus_E2_pp"]
            rows.append({"dataset": DSN[ds], "population": sub.replace("pilot_", ""), "n": e["n"],
                         "valid_rate": e["valid_response_rate"], "non_abstention_coverage": e["non_abstention_coverage"],
                         "abstentions": e["abstentions"], "invalid": e["invalid"], "gt_in_top2": e["top2_availability"],
                         "teacher_candidate_accuracy": e["candidate_disambiguation_accuracy"],
                         "teacher_AUROC": e["teacher_score_AUROC_gt_top2_vs_top1"],
                         "teacher_minus_E2_acc_pp": d["mean"], "CI95_low": d["ci95"][0], "CI95_high": d["ci95"][1],
                         "teacher_vs_E2_disagree": e["teacher_vs_E2"]["disagree"], "cost_usd": e["cost_usd"],
                         "cost_per_beneficial_usd": e["cost_per_beneficial_correction_usd"]})
    return pd.DataFrame(rows)


def pair_table(g):
    rows = []
    for ds in DATASETS_:
        ev = g["pilot"].get(ds)
        if not ev:
            continue
        for p, v in ev["pilot_natural"]["pairs"].items():
            rows.append({"dataset": DSN[ds], "pair": p, "n": v["n"], "coverage": v["coverage"],
                         "teacher_accuracy": v["teacher"]["accuracy"], "teacher_beneficial": v["teacher"]["beneficial"],
                         "teacher_harmful": v["teacher"]["harmful"],
                         "E2_accuracy": v["E2_conditional_seed_mean_accuracy"]})
    return pd.DataFrame(rows).sort_values(["dataset", "n"], ascending=[True, False]) if rows else pd.DataFrame()


def cache_table(g):
    rows = []
    for ds in DATASETS_:
        c = g["cache"].get(ds)
        if not c:
            continue
        rows.append({"dataset": DSN[ds], "generated": c["generated"], "invalid": c["invalid"],
                     "abstained": c["abstained"], "gt_outside_top2": c["gt_outside_top2"],
                     "teacher_disagrees_with_gt": c["incorrect_teacher_decisions"], "accepted": c["accepted"],
                     "accepted_keep": c["accepted_keep"], "accepted_switch": c["accepted_switch"],
                     "training_targets": c.get("training_targets"),
                     "smooth_fallback_fraction": (c.get("smooth_control") or {}).get("fallback_fraction")})
    return pd.DataFrame(rows)


# ============================================================================ Stage 07 tables
def stage07_tables():
    p = R7 / "tables/S7_aggregate_mean_sd.csv"
    if not p.exists():
        return None, None
    agg = pd.read_csv(p)
    cols = ["dataset", "method", "point", "n_seeds", "mIoU_mean", "mIoU_sd", "OA_mean", "OA_sd", "mAcc_mean",
            "macro_F1_mean", "corrected_mean", "corrupted_mean", "net_corrected_mean", "HCR_mean",
            "mean_IoU_excl_Road_marking_mean"]
    v = agg[(agg.subset == "full")][[c for c in cols if c in agg]].copy()
    v["method"] = pd.Categorical(v["method"], METHODS, ordered=True)
    v = v.sort_values(["dataset", "point", "method"])
    for c in v.columns:
        if c.endswith(("_mean", "_sd")) and not c.startswith(("net_", "corrected", "corrupted")):
            v[c] = v[c] * 100
    v["dataset"] = v["dataset"].map(DSN)
    v["method"] = v["method"].astype(str)
    save_table(R7, v, "T7_02_validation_full", "Full validation split; mIoU/OA/mAcc/F1/HCR in %, corrections in raw "
                                               "points; mean and sample SD over 3 seeds (E0 fixed)", 2)
    pr_p = R7 / "tables/S7_paired_seed_differences.csv"
    pr = pd.read_csv(pr_p) if pr_p.exists() and pr_p.stat().st_size > 2 else pd.DataFrame()
    if len(pr):
        q = pr[(pr.subset == "full") & pr.metric.isin(["mIoU", "OA", "mAcc", "macro_F1", "net_corrected",
                                                        "mean_IoU_excl_Road_marking"])]
        q = q[["dataset", "point", "comparison", "metric", "unit", "n_seeds", "mean", "sd", "per_seed",
               "all_seeds_same_sign"]].copy()
        q["dataset"] = q["dataset"].map(DSN)
        save_table(R7, q, "T7_03_paired_seed_differences", "Paired seed-wise differences on the full validation split "
                                                           "(same seed = same initial state and sample stream)", 3)
        return v, q
    return v, None


# ============================================================================ texts
def authorization_md(g):
    s2 = g["s02"]
    acc = s2.get("shared_account_facts", {})
    cred = s2.get("credential_context", {})
    auth = s2.get("authorization_record", {})
    pf = g["preflight"] or {}
    L = ["# Stage 06 — Authorization and API readiness", "", f"Checked {s2.get('checked')}.", "",
         "| Dataset | Status | Licence | Open reasons |", "|---|---|---|---|"]
    for ds in DATASETS_:
        d = s2.get("datasets", {}).get(ds, {})
        L.append(f"| {DSN[ds]} | **{d.get('status')}** | {d.get('licence') or '–'} | "
                 + ("<br>".join(d.get("reasons", [])) or "none") + " |")
    L += ["", "## 1. Credential security",
          f"- The Linux account is shared: {acc.get('login_sessions_this_account')} login sessions; "
          f"{acc.get('tmux_sessions_not_this_project')} of {acc.get('tmux_sessions_total')} tmux sessions belong to other "
          "projects.",
          f"- Key file permissions: mode {s2.get('key_file_metadata', {}).get('mode')}, directory "
          f"{s2.get('key_file_metadata', {}).get('dir_mode')}. These restrict other accounts, not other people "
          "using this account.",
          f"- Credential context: **{cred.get('status')}**. The execution context is NOT private "
          f"(`private_execution_context_confirmed: {auth.get('private_execution_context_confirmed')}`)."]
    if cred.get("status") == "OWNER_ACCEPTED_SHARED_ACCOUNT_RISK":
        L.append(f"  - The API account owner explicitly accepted the residual credential-exposure risk "
                 f"(accepted by {cred.get('accepted_by')}, {cred.get('date')}; scope: {cred.get('scope')}).")
    L += ["- Remaining controls:",
          "  - the key is read only inside the controller process;",
          "  - it never appears in process arguments, logs, configs, notebooks, git, tmux metadata or Windows;",
          "  - `store=false`; SDK retries are disabled.",
          "", "## 2. Dataset basis (research owner's decision, not copyright-holder permission)"]
    for ds in DATASETS_:
        d = (auth.get("datasets") or {}).get(ds) or {}
        L += [f"### {DSN[ds]}", f"- Decision: external processing authorised = {d.get('external_processing_authorized')}"
              f" by {d.get('determined_by')} on {d.get('date')}.", f"- Licence: {d.get('licence')}.",
              f"- Basis: {d.get('basis')}"]
        L += [f"- Condition: {c}" for c in d.get("conditions") or []]
        if d.get("remaining_uncertainty"):
            L.append(f"- Remaining uncertainty: {d['remaining_uncertainty']}")
    L += ["", "**What is transmitted:** the teacher_payload_v1 allowlist, about 70 rounded numbers per training voxel:",
          "- shape descriptors, neighbourhood extents, relative heights and a voxel count;",
          "- backbone probability summaries and neighbourhood predicted-class shares;",
          "- the two candidate class names and an anonymous ID.",
          "",
          "**Never transmitted:** coordinates, raw points, RGB, intensity, ground-truth labels, scene or file names, and "
          "validation or held-out data."]
    if pf:
        u = (pf.get("standard") or {}).get("usage") or {}
        L += ["", "## 3. API preflight (synthetic payloads only)",
              f"- Model access: `{(pf.get('model') or {}).get('id')}` (alias; no dated snapshot listed).",
              f"- Standard request with the strict schema: {(pf.get('standard') or {}).get('status')}.",
              f"  - Usage: {u.get('input_tokens')} input, {u.get('output_tokens')} output (of which "
              f"{u.get('reasoning_tokens')} reasoning) tokens.",
              "  - The nullable `candidate_index` enum is accepted in strict mode.",
              f"- One-request Batch on /v1/responses: {(pf.get('batch') or {}).get('status')} in "
              f"{(pf.get('batch') or {}).get('seconds')} s.",
              f"- SDK: openai {s2.get('sdk_version')}.",
              "- Pricing (OpenAI documentation, 2026-12-12), per 1M tokens: Standard $1.00 / $5.00, "
              "Batch $0.50 / $2.50.",
              "- Usage before this execution: the application ledger was empty. The provider usage dashboard was not "
              "queried: that needs an admin key, which was not provided."]
    return "\n".join(L)


def stage06_md(g, pil, crit, qual, cache, cost):
    st = g["status"]
    led = g["ledger"].get("summary", {})
    fr = g["frozen"]
    if not len(pil):
        return ("# Stage 06 final report\n\nStatus: **" + str(st.get("status")) + "**\n\nThe teacher pilot did not run "
                "(see AUTHORIZATION_STATUS.md and research_logs/ugl_net_stage06_07/EXECUTION_STATUS.json).\n")
    L = ["# Stage 06 final report — GPT-6.1 Terra offline teacher", "", f"Status: **{st.get('status')}** · {now()}", "",
         "## Teacher configuration (frozen before the pilot responses were read)",
         f"- Model and versions: model `{fr['model']}`, prompt `{fr['prompt_version']}`, schema "
         f"`{fr['schema_version']}`, payload `{fr['payload_version']}`.",
         f"- Request settings: reasoning effort `{fr['reasoning_effort']}`, max_output_tokens "
         f"{fr['max_output_tokens']}, store=false.",
         f"- Frozen-config sha256: {fr['sha256'][:16]}…, frozen at {fr['frozen_at']}.",
         "- Acceptance rule: pre-declared in configs/ugl_net/teacher_openai.yaml (frozen copy in the config).", "",
         "## Prompt development (30 samples per dataset; not used for assessment or training)"]
    for ds in DATASETS_:
        d = g["dev"].get(ds)
        if d:
            L.append(f"- {DSN[ds]}: {d['requests']} requests {d['status_counts']}; max output tokens observed "
                     f"{d['output_tokens_max']} (reasoning {d['reasoning_tokens_max']}).")
    L += ["", "## Frozen pilot — response quality", "", md_table(qual, 3), "",
          "## Frozen pilot — teacher vs E0 / E2 / probability-only (same samples)", "", md_table(pil, 3), "",
          "## Pre-declared acceptance decision (natural pilot)", "", md_table(crit, 2), ""]
    if len(cache):
        L += ["## Teacher cache (generation; training split only)", "", md_table(cache, 3), ""]
    L += ["## API expenditure (application ledger, reconciled from usage reported by the API)", "",
          md_table(cost, 4) if len(cost) else "", "",
          f"- Reconciled: {led.get('reconciled_cost_usd', 0):.4f} USD.",
          f"- Unresolved reservations: {led.get('unresolved_reservations_usd', 0):.4f} USD.",
          f"- Remaining safe application budget: {led.get('remaining_safe_budget_usd', 0):.4f} USD (authorised "
          "4.50 USD, including a 0.20 USD reserve).",
          "- These are application-side estimates. They are not the provider balance and not a billing hard stop.", "",
          "## Notes",
          "- Pilot responses were never used as training targets; prompt-development samples were never assessed.",
          "- Validation and held-out data were never transmitted.",
          "- The pilot is small (natural n ≈ 170 per dataset); paired confidence intervals are descriptive.",
          "- SYNTHETIC mock runs exercised the code only and are not reported as teacher results."]
    return "\n".join(L)


def stage07_md(g, val, pr, vd):
    st = g["status"]
    sm = g["smoke"]
    sc = g["selfcheck"] or {}
    n = g["n_completed"]
    L = ["# Stage 07 final report — E3 distillation and the E2-Smooth control", "",
         f"Status: **{st.get('status')}** · {n}/12 E3 / E2-Smooth runs COMPLETED", "",
         "## Protocol (matched)",
         "- Identical to E2:",
         "  - frozen PointNet++ backbone, student architecture and initial state per seed;",
         "  - training population (10 % uncertainty gate), optimizer, scheduler and sample stream;",
         "  - 50 epochs = 25,000 updates;",
         "  - model selection by validation mIoU.",
         "- E3 objective: L_E2 + 0.30 · BCE(z, q_teacher) on the teacher targets that the E2 stream draws.",
         "- E2-Smooth: the same hits, weight and normalisation, with q = the mean teacher score of the same (GT "
         "target, candidate pair). It controls for soft-label smoothing without per-sample teacher knowledge.",
         "- Evaluation (validation only):",
         "  - primary point: 5 % gate, threshold 0.50;",
         "  - Stage 05B calibrated points: Toronto 2 %/0.30, Paris 2 %/0.75.",
         "- Equivalence checks:",
         "  - E3 with KD weight 0 is bit-identical to E2 (" + ", ".join(
             f"{DSN[d]}: {sm[d]['w0_identical_state_hash']}" for d in DATASETS_ if sm.get(d)) + ");",
         f"  - the analysis reproduces historical E2 exactly (max |ΔmIoU| {sc.get('max_abs_diff_mIoU')}).", ""]
    if val is not None:
        L += ["## Validation results (full split; % except raw-point corrections)", "", md_table(val, 2), ""]
    if pr is not None and len(pr):
        L += ["## Paired seed-wise differences", "", md_table(pr, 3), "",
              "## Pre-declared reading",
              "E3 outperforms only if its mean paired mIoU gain at the primary point is > 0 against BOTH E2 and "
              "E2-Smooth, with every seed of the same sign. n = 3 seeds, so this is descriptive.", "",
              "```", json.dumps(vd, indent=1), "```", ""]
    cov_p, eff_p = R7 / "tables/S7_teacher_target_coverage.csv", R7 / "tables/S7_efficiency.csv"
    if cov_p.exists() and cov_p.stat().st_size > 2 and len(pd.read_csv(cov_p)):
        L += ["## Teacher-target coverage in training", "", md_table(pd.read_csv(cov_p), 3), ""]
    if eff_p.exists() and eff_p.stat().st_size > 2:
        L += ["## Efficiency", "", md_table(pd.read_csv(eff_p), 2), "",
              "Inference uses only the student. The teacher is offline: 0 API calls and 0 USD per inference.", ""]
    if (R7 / "figures/F7_01_validation_mIoU_primary.png").exists():
        L += ["![validation mIoU](figures/F7_01_validation_mIoU_primary.png)", ""]
    if n < 12:
        L += [f"**{12 - n} of the 12 planned runs were not completed.** Datasets without a validated teacher cache "
              "were not trained."]
    L += ["", "## Stage 08", "Not started. No held-out scene was read."]
    return "\n".join(L)


def verdict(pr):
    if pr is None or not len(pr):
        return {}
    out = {}
    for ds in pr.dataset.unique():
        q = pr[(pr.dataset == ds) & (pr.point == "primary") & (pr.metric == "mIoU")]
        a, b = q[q.comparison == "E3 - E2"], q[q.comparison == "E3 - E2_Smooth"]
        if not len(a) or not len(b):
            continue
        a, b = a.iloc[0], b.iloc[0]
        win = a["mean"] > 0 and b["mean"] > 0 and bool(a["all_seeds_same_sign"]) and bool(b["all_seeds_same_sign"])
        out[ds] = {"E3_minus_E2_pp": float(a["mean"]), "E3_minus_E2_Smooth_pp": float(b["mean"]),
                   "E3_outperforms_both_consistently": bool(win)}
    return out


def main():
    g = gather()
    for d in (R6, R7):
        d.mkdir(parents=True, exist_ok=True)
    pil, crit = pilot_tables(g)
    qual, cache, cost, pt = quality_table(g), cache_table(g), cost_table(g), pair_table(g)
    if len(pil):
        save_table(R6, pil, "T6_02_pilot_teacher_vs_baselines", "Frozen pilot: teacher vs E0 / E2 / probability-only "
                                                                 "on the same samples", 3)
        save_table(R6, qual, "T6_03_pilot_response_quality", "Frozen pilot response quality and teacher-E2 paired "
                                                              "accuracy difference (anchor bootstrap)", 3)
        save_table(R6, crit, "T6_04_acceptance", "Pre-declared acceptance criteria (natural pilot)", 2)
    if len(pt):
        save_table(R6, pt, "T6_05_pilot_pairs", "Natural pilot by directed candidate pair", 3)
    if len(cache):
        save_table(R6, cache, "T6_06_teacher_cache", "Teacher cache inventory (generation responses)", 3)
    if len(cost):
        save_table(R6, cost, "T6_07_api_cost", "API usage and reconciled cost by phase (application ledger)", 4)
    val, pr = stage07_tables()
    vd = verdict(pr)
    for ext in ("csv", "md", "tex"):     # superseded by T7_02_validation_full
        (R7 / "tables" / f"T7_02_validation_primary.{ext}").unlink(missing_ok=True)
    W6 = {"AUTHORIZATION_STATUS.md": authorization_md(g),
          "STAGE06_FINAL_REPORT_EN.md": stage06_md(g, pil, crit, qual, cache, cost),
          "API_COST_REPORT.md": "# API cost report\n\n" + (md_table(cost, 4) if len(cost) else "No request.") +
                                "\n\nApplication-side ledger reconciled from usage reported by the API; not the provider "
                                "balance.\n",
          "TEACHER_PILOT_REPORT.md": "# Teacher pilot report\n\n" + (md_table(qual, 3) + "\n\n" + md_table(pil, 3) +
                                                                      "\n\n" + md_table(crit, 2) if len(pil) else "NOT RUN."),
          "TEACHER_QUALITY_REPORT.md": "# Teacher quality by candidate pair (natural pilot)\n\n" +
                                       (md_table(pt, 3) if len(pt) else "NOT RUN."),
          "TEACHER_CACHE_REPORT.md": "# Teacher cache report\n\n" + (md_table(cache, 3) if len(cache) else
                                                                      "NOT CREATED (no dataset passed the pilot).")}
    W6["STAGE06_FINAL_REPORT.md"] = W6["STAGE06_FINAL_REPORT_EN.md"]   # Vietnamese summary: final chat report + diary
    en7 = stage07_md(g, val, pr, vd)
    W7 = {"STAGE07_FINAL_REPORT_EN.md": en7, "STAGE07_FINAL_REPORT.md": en7,
          "E3_ARCHITECTURE_REPORT.md": en7.split("## Validation results")[0].replace(
              "Stage 07 final report — E3 distillation and the E2-Smooth control", "E3 architecture report"),
          "VALIDATION_COMPARISON.md": "# Validation comparison\n\n" + (md_table(val, 2) if val is not None else "") + "\n",
          "FINAL_EVALUATION_READINESS.md": "# Final (held-out) evaluation readiness\n\nStage 08 was not started and no "
                                           "held-out scene was read. " +
                                           (f"{g['n_completed']}/12 matched runs exist; a held-out evaluation needs an "
                                            "explicit Stage 08 instruction.\n")}
    if g["n_completed"]:
        W7["MATCHED_CONTROL_ANALYSIS.md"] = "# Matched control analysis\n\n" + (md_table(pr, 3) if pr is not None else "") + \
            "\n\n```\n" + json.dumps(vd, indent=1) + "\n```\n"
        W7["MULTI_SEED_ANALYSIS.md"] = "# Multi-seed analysis\n\n" + (md_table(val, 2) if val is not None else "") + "\n"
        W7["DISTILLATION_ANALYSIS.md"] = en7
    else:
        for fn in ("MATCHED_CONTROL_ANALYSIS.md", "MULTI_SEED_ANALYSIS.md", "DISTILLATION_ANALYSIS.md"):
            W7[fn] = "# " + fn[:-3].replace("_", " ").title() + "\n\nNOT RUN: no E3 / E2-Smooth run completed.\n"
    for k, v in W6.items():
        (R6 / k).write_text(v + "\n")
    for k, v in W7.items():
        (R7 / k).write_text(v + "\n")
    led = g["ledger"].get("summary", {})
    dec = {ds: (g["pilot"][ds] or {}).get("acceptance", {}).get("decision") for ds in DATASETS_}
    save_json(LOGS / "EXPERIMENT_REGISTRY.json",
              {"created": now(), "runs": {k: (v or {"status": "NOT_STARTED"}) for k, v in g["runs"].items()},
               "teacher_cache": {ds: (g["cache"][ds] or "NOT_CREATED") for ds in DATASETS_}, "pilot_decisions": dec})
    save_json(R6 / "STAGE06_STATUS.json", {"status": g["status"].get("status"), "datasets": g["status"].get("datasets"),
                                           "budget": led, "pilot": dec})
    save_json(R7 / "STAGE07_STATUS.json", {"status": g["status"].get("status"), "verdict": vd,
                                           "runs": {k: (v or {}).get("status", "NOT_STARTED") for k, v in g["runs"].items()}})
    print("STAGE06_07_REPORT_DONE")


if __name__ == "__main__":
    main()
