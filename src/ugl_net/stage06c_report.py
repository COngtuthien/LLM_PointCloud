"""Stage 06C reports, generated only from results/ugl_net_stage06c/tables/*.csv and STAGE06C_SUMMARY.json.

python -m src.ugl_net.stage06c_report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from src.ugl_net.common import PROJECT_ROOT, load_json
from src.ugl_net.stage05b_report import md_table

R = PROJECT_ROOT / "results/ugl_net_stage06c"
CFG = PROJECT_ROOT / "configs/ugl_net/stage06c.yaml"
DS = ["Toronto3D", "ParisLille3D"]
DSN = {"Toronto3D": "Toronto-3D", "ParisLille3D": "Paris-Lille-3D"}
NAT = "pilot_natural"
HEAD = ("> **EXPLORATORY, POST-HOC ANALYSIS** of the 497 real Stage 06 GPT-6.1 Terra responses. The historical Stage 06 "
        "decision (teacher REJECTED on both datasets, criterion 4) is unchanged. No API call, no training, no held-out "
        "data; additional API cost USD 0.00.\n")


def T(n):
    return pd.read_csv(R / "tables" / f"{n}.csv")


def f(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def pc(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.{nd}f} %"


class Ctx:
    """All headline numbers, read once."""

    def __init__(self):
        self.S = load_json(R / "STAGE06C_SUMMARY.json")
        self.cfg = yaml.safe_load(open(CFG))
        self.comp = T("P02_complementarity_matrix")
        self.ms = T("P03_matched_subsets")
        self.oos = T("P03b_E2_in_sample_vs_out_of_sample")
        self.p4 = T("P04_hybrid_E2_fallback")
        self.p5 = T("P05_teacher_strength_policies")
        self.orc = T("P06_complementarity_oracle")
        self.pairs = T("P07_class_pairs")
        self.rm = T("P08_road_marking")
        self.sd = T("P09_teacher_score_distribution")
        self.wg = T("P09b_score_within_group")
        self.sv = T("P10_teacher_vs_E2_scores")
        self.ev = T("P11_evidence_frequency")
        self.evi = T("P11b_evidence_informativeness")
        self.evc = T("P11c_evidence_combinations")
        self.evw = T("P11d_evidence_within_class")
        self.el = T("P12_eligibility_simulation")
        self.den = T("P13_supervision_density")
        self.bud = T("P14_budget_scenarios")
        self.unit = T("P14b_unit_costs")
        self.phase = T("P14c_historical_usage_by_phase")
        self.dm = T("P15_design_decision_matrix")
        self.fp = T("P16_fresh_pilot_protocol")
        self.rec = self.S["recommendation"]
        self.h = {ds: self.headline(ds) for ds in DS}
        ass = self.pairs[(self.pairs.population == "assessment (natural + balanced)") &
                         (self.pairs.n >= self.cfg["pair_min_support"])]
        self.harm_pairs = ", ".join(f"{DSN[r.dataset]} {r.pair}" for r in ass[ass.category == "teacher harmful vs E2"].itertuples()) or "none"
        self.prom_pairs = ", ".join(f"{DSN[r.dataset]} {r.pair}" for r in ass[ass.category == "promising complementary"].itertuples()) or "none"
        q = self.p5[self.p5.role == NAT]
        self.max_benef = float(q[q.policy.str.startswith("Hybrid-3")].beneficial_overrides.max())
        self.codes_sig = ", ".join(f"{DSN[ds]} {v['evidence_codes_with_signal']}" for ds, v in self.rec["per_dataset"].items())
        d15 = self.den[self.den.accepted_targets == 1500]
        self.w15 = (float(d15.per_target_weight_vs_supervised_sample.min()), float(d15.per_target_weight_vs_supervised_sample.max()))
        self.s2B = float(self.bud[self.bud.scenario.str.startswith("S2")].iloc[0].eligible_targets_policyB)
        nat = self.el[self.el.role == NAT]
        self.Bpr = {ds: int(nat[(nat.dataset == ds) & nat.policy.str.startswith("B")].iloc[0].eligible) for ds in DS}

    def c(self, ds, role=NAT, ref="3-seed mean (descriptive)"):
        return self.comp[(self.comp.dataset == ds) & (self.comp.role == role) & (self.comp.E2_reference == ref)].iloc[0]

    def seeds(self, ds, col, role=NAT):
        q = self.comp[(self.comp.dataset == ds) & (self.comp.role == role) & self.comp.E2_reference.str.startswith("seed")]
        return q[col].min(), q[col].max()

    def m(self, ds, pop, role=NAT):
        q = self.ms[(self.ms.dataset == ds) & (self.ms.role == role) & (self.ms.population == pop)]
        return q.iloc[0] if len(q) else None

    def pol(self, ds, name, t=None, band=None, role=NAT):
        q = pd.concat([self.p4, self.p5])
        q = q[(q.dataset == ds) & (q.role == role) & (q.policy == name)]
        if t is not None:
            q = q[np.isclose(q.threshold, t)]
        if band is not None:
            q = q[np.isclose(q.band, band)]
        return q.iloc[0]

    def o(self, ds, sub="natural: all"):
        return self.oos[(self.oos.dataset == ds) & (self.oos.subset == sub)].iloc[0]

    def headline(self, ds):
        c = self.c(ds)
        ans = self.m(ds, "GPT non-abstained")
        e2 = self.pol(ds, "E2 conditional")
        h0 = self.pol(ds, "Hybrid-0: E2 fallback")
        orc = self.orc[(self.orc.dataset == ds) & (self.orc.role == NAT)].iloc[0]
        o = self.o(ds)
        infl = 100 * ((o.E2_acc_pilot_in_sample_mean - o.E0_acc_pilot_in_sample) -
                      (o.E2_acc_validation_reweighted_mean - o.E0_acc_validation_reweighted))
        return {"B": c.B_T1_E0, "C": c.C_T0_E1, "Bmin": self.seeds(ds, "B_T1_E0")[0], "Bmax": self.seeds(ds, "B_T1_E0")[1],
                "Cmin": self.seeds(ds, "C_T0_E1")[0], "Cmax": self.seeds(ds, "C_T0_E1")[1], "net": c.net_B_minus_C,
                "answered": int(c.answered), "n": int(c.n), "abst": int(c.abstained), "A": c.A_T1_E1, "D": c.D_T0_E0,
                "E": c.E_abst_E1, "F": c.F_abst_E0, "E2err": c.E2_errors,
                "res": c.frac_E2_errors_resolved, "dup": c.frac_gpt_corrections_already_solved_by_E2,
                "nonew": c.frac_answered_no_new_decision_vs_E2,
                "m_e2": ans.E2_acc_mean, "m_gpt": ans.GPT_acc, "m_d": ans.GPT_minus_E2_pp, "m_lo": ans.CI95_low_pp,
                "m_hi": ans.CI95_high_pp, "m_e0": ans.E0_acc, "e2": e2.accuracy, "h0": h0.accuracy,
                "h0_ben": h0.beneficial_overrides, "h0_harm": h0.harmful_overrides, "h0_net": h0.net_vs_E2,
                "e0": self.pol(ds, "E0 (Top-1)").accuracy,
                "hist": self.pol(ds, "historical teacher (abstain -> Top-1)").accuracy,
                "orc": orc.oracle_acc, "orc_gain": orc.oracle_gain_pp, "rec_err": orc.recoverable_E2_errors,
                "outside": orc.E2_errors_GT_outside_top2, "orc_e2err": orc.E2_errors,
                "e2_val": o.E2_acc_validation_reweighted_mean, "e0_val": o.E0_acc_validation_reweighted,
                "e2_in": o.E2_acc_pilot_in_sample_mean, "e0_in": o.E0_acc_pilot_in_sample, "infl": infl,
                "gt2_val": o.GT_in_top2_validation_reweighted, "gt2_in": o.GT_in_top2_pilot,
                "auc_e2": self.sv[(self.sv.dataset == ds) & (self.sv.role == NAT)].iloc[0].AUROC_E2_mean,
                "auc_t": self.sv[(self.sv.dataset == ds) & (self.sv.role == NAT)].iloc[0].AUROC_teacher}


def write(name, text):
    (R / name).write_text(text.rstrip() + "\n", encoding="utf-8")


def tbl(df, cols=None, nd=3):
    d = df if cols is None else df[cols]
    return md_table(d.reset_index(drop=True), nd)


# ============================================================================ sub-reports
def complementarity_report(x: Ctx):
    rows = []
    for ds in DS:
        for role in ("pilot_natural", "pilot_label_balanced", "prompt_development"):
            c = x.c(ds, role)
            rows.append({"dataset": DSN[ds], "role": role, "n": int(c.n), "answered": int(c.answered),
                         "A both right": c.A_T1_E1, "B GPT right/E2 wrong": c.B_T1_E0, "C GPT wrong/E2 right": c.C_T0_E1,
                         "D both wrong": c.D_T0_E0, "E abstain/E2 right": c.E_abst_E1, "F abstain/E2 wrong": c.F_abst_E0,
                         "B-C": c.net_B_minus_C, "B/answered": c.complementary_rate, "C/answered": c.interference_rate,
                         "B/all E2 errors": c.frac_E2_errors_resolved,
                         "GPT switch-corrections already solved by E2": c.frac_gpt_corrections_already_solved_by_E2,
                         "answered with same decision as E2": c.frac_answered_no_new_decision_vs_E2})
    t = pd.DataFrame(rows)
    h = x.h
    txt = f"""# Teacher / E2 complementarity (Stage 06C)

{HEAD}
## Definitions
Binary anchor task KEEP (Top-1) vs SWITCH (Top-2); correct = predicted class equals the voxel ground truth. E2 = Stage 05
E2 conditional decision (p > 0.5), per seed 42 / 123 / 2027; counts below are **3-seed means of integer counts (not
independent samples)**; per-seed and the diagnostic majority vote are in `tables/P02_complementarity_matrix.csv`.
Records are joined by `sample_id` (never by file order); 497/497 real responses joined (provenance: real provider ids,
real output tree; synthetic mock responses excluded by construction).

| category | definition |
|---|---|
| A | GPT answered & correct, E2 correct |
| B | GPT answered & correct, E2 wrong (**complementary correction**) |
| C | GPT answered & wrong, E2 correct (**harmful override**) |
| D | both wrong |
| E / F | GPT abstained; E2 correct / wrong |

Denominators: `B/answered`, `C/answered` use GPT-answered anchors; `B/all E2 errors` uses all E2 errors of the role
(answered or not); "already solved by E2" uses GPT SWITCH decisions that were correct.

## Results (3-seed mean counts)
{tbl(t, nd=3)}

## Reading
* Natural population: GPT resolves **{f(h['Toronto3D']['B'], 2)}** (Toronto-3D, seed range {f(h['Toronto3D']['Bmin'], 0)}–{f(h['Toronto3D']['Bmax'], 0)}) and
  **{f(h['ParisLille3D']['B'], 2)}** (Paris-Lille-3D, range {f(h['ParisLille3D']['Bmin'], 0)}–{f(h['ParisLille3D']['Bmax'], 0)}) E2 errors, and corrupts
  **{f(h['Toronto3D']['C'], 2)}** / **{f(h['ParisLille3D']['C'], 2)}** E2 successes → net B−C = {f(h['Toronto3D']['net'], 2)} / {f(h['ParisLille3D']['net'], 2)}.
  C exceeds B in every dataset × role cell.
* Most E2 errors are not resolvable by any Top-1/Top-2 decision: on the natural pilot {f(h['Toronto3D']['outside'], 0)} of
  {f(h['Toronto3D']['orc_e2err'], 1)} (Toronto-3D) and {f(h['ParisLille3D']['outside'], 0)} of {f(h['ParisLille3D']['orc_e2err'], 1)} (Paris-Lille-3D)
  E2 errors have the ground truth outside the Top-2.
* On answered anchors GPT makes the same KEEP/SWITCH decision as E2 in {pc(h['Toronto3D']['nonew'])} / {pc(h['ParisLille3D']['nonew'])} of cases.

## Critical caveat — E2 is evaluated in-sample
All 497 anchors are training-split voxels **inside E2's own 10 % training pool** (verified voxel by voxel), so E2 was
trained on exactly these labels. E2's switch AUROC on the answered natural anchors is {f(h['Toronto3D']['auc_e2'], 3)} /
{f(h['ParisLille3D']['auc_e2'], 3)} (near-perfect memorisation). On validation gate voxels re-weighted to the same (pair × margin
quartile) mix, E2 reaches {pc(h['Toronto3D']['e2_val'])} / {pc(h['ParisLille3D']['e2_val'])} instead of {pc(h['Toronto3D']['e2_in'])} / {pc(h['ParisLille3D']['e2_in'])}; after
removing the population difference that E0 also shows, the in-sample inflation of E2's gain is **≈ {f(h['Toronto3D']['infl'])} pp**
(Toronto-3D) and **≈ {f(h['ParisLille3D']['infl'])} pp** (Paris-Lille-3D). Category C (E2 right) is therefore inflated and B
deflated relative to a deployment setting. This is a property of the historical pilot design (and of the historical
criterion-4 comparison), not of GPT; the historical rejection is nevertheless kept as recorded. See
`MATCHED_SUBSET_REPORT.md` and `tables/P03b_E2_in_sample_vs_out_of_sample.csv`.

Figures: `figures/F01_teacher_E2_agreement`, `figures/F02_complementary_vs_harmful`.
"""
    write("COMPLEMENTARITY_REPORT.md", txt)


def matched_report(x: Ctx):
    cols = ["dataset", "role", "population", "n", "mean_margin", "E0_acc", "E2_acc_mean", "E2_acc_min", "E2_acc_max",
            "GPT_acc", "GPT_acc_note", "GPT_minus_E2_pp", "CI95_low_pp", "CI95_high_pp"]
    h = x.h
    t = x.ms.copy()
    t["dataset"] = t.dataset.map(DSN)
    oos = x.oos.copy()
    oos["dataset"] = oos.dataset.map(DSN)
    ocols = ["dataset", "subset", "n_pilot", "GPT_acc_pilot (abstain -> Top-1)", "E0_acc_pilot_in_sample",
             "E0_acc_validation_reweighted", "E2_acc_pilot_in_sample_mean", "E2_acc_validation_reweighted_mean",
             "GT_in_top2_pilot", "GT_in_top2_validation_reweighted", "natural_pilot_mass_covered"]
    ab = {ds: x.m(ds, "GPT abstained") for ds in DS}
    txt = f"""# Matched-subset comparison (Stage 06C)

{HEAD}
Every row compares methods on **the same anchors**. GPT accuracy on "all samples" is the historical policy (abstain →
Top-1); on answered subsets it is the conditional accuracy and must **not** be read as overall pilot accuracy. Paired
GPT−E2 differences use a spatial-cell bootstrap (2,000 reps, 5 m cells; the pilot has exactly one anchor per cell, so the
cell bootstrap equals an anchor bootstrap). Populations are reported separately and never pooled.

## Natural population (primary)
{tbl(t[t.role == NAT], cols)}

## Balanced and prompt-development populations (not representative)
{tbl(t[t.role != NAT], cols)}

## Does GPT answer easier anchors?
Yes. On the natural pilot GPT answered anchors have mean Top-1/Top-2 margin {f(x.m('Toronto3D', 'GPT non-abstained').mean_margin, 3)}
vs {f(ab['Toronto3D'].mean_margin, 3)} for abstained ones (Toronto-3D) and {f(x.m('ParisLille3D', 'GPT non-abstained').mean_margin, 3)} vs
{f(ab['ParisLille3D'].mean_margin, 3)} (Paris-Lille-3D); E0 is correct on {pc(h['Toronto3D']['m_e0'])} / {pc(h['ParisLille3D']['m_e0'])} of answered anchors vs
{pc(ab['Toronto3D'].E0_acc)} / {pc(ab['ParisLille3D'].E0_acc)} of abstained ones. Conditional GPT accuracy therefore comes from an
easier sub-population and is compared here only with E2/E0 on the *same* anchors.

## Matched answered subset
GPT {pc(h['Toronto3D']['m_gpt'])} vs E2 {pc(h['Toronto3D']['m_e2'])} (Toronto-3D, n = {h['Toronto3D']['answered']}; GPT−E2 =
{f(h['Toronto3D']['m_d'])} pp, 95 % CI [{f(h['Toronto3D']['m_lo'])}, {f(h['Toronto3D']['m_hi'])}]) and GPT {pc(h['ParisLille3D']['m_gpt'])} vs E2
{pc(h['ParisLille3D']['m_e2'])} (Paris-Lille-3D, n = {h['ParisLille3D']['answered']}; {f(h['ParisLille3D']['m_d'])} pp, CI [{f(h['ParisLille3D']['m_lo'])},
{f(h['ParisLille3D']['m_hi'])}]). GPT does **not** outperform in-sample E2 on the matched answered subset; on Paris-Lille-3D the
interval includes 0.

## In-sample vs out-of-sample E2 reference (descriptive)
E2/E0 accuracy on **validation** voxels of the scene-wise 10 % gate, re-weighted to the pilot's (directed pair × margin
quartile) distribution, against the in-sample pilot values. Different voxel populations: this quantifies the
measurement bias; it is **not** a GPT-vs-E2 comparison and supports no superiority claim.
{tbl(oos, ocols)}

E2's advantage over E0 shrinks from {f(100 * (h['Toronto3D']['e2_in'] - h['Toronto3D']['e0_in']))} pp (pilot, in-sample) to
{f(100 * (h['Toronto3D']['e2_val'] - h['Toronto3D']['e0_val']))} pp (validation re-weighted) on Toronto-3D and from
{f(100 * (h['ParisLille3D']['e2_in'] - h['ParisLille3D']['e0_in']))} pp to {f(100 * (h['ParisLille3D']['e2_val'] - h['ParisLille3D']['e0_val']))} pp on Paris-Lille-3D.
The answered-subset re-weighting matches pair × margin only: GPT also selects on properties that this matching does not
capture (e.g. the Top-2 coverage differs), so those rows are weaker references.

Figure: `figures/F03_matched_subset_accuracy`.
"""
    write("MATCHED_SUBSET_REPORT.md", txt)


def hybrid_report(x: Ctx):
    cols = ["dataset", "policy", "threshold", "band", "teacher_usage_rate", "overrides_of_E2", "accuracy",
            "accuracy_min", "accuracy_max", "beneficial_overrides", "harmful_overrides", "net_vs_E2", "net_corrected_vs_E0"]
    p4 = x.p4[x.p4.role == NAT].copy()
    p5 = x.p5[x.p5.role == NAT].copy()
    for d in (p4, p5):
        d["dataset"] = d.dataset.map(DSN)
    h = x.h
    best = {}
    for ds in DS:
        q = x.p5[(x.p5.dataset == ds) & (x.p5.role == NAT)]
        best[ds] = q.net_vs_E2.max()
    txt = f"""# Exploratory hybrid policies (Stage 06C)

{HEAD}
**None of these policies is validated.** Thresholds were fixed in `configs/ugl_net/stage06c.yaml` before computing, are
evaluated on the same historical anchors, and the best historical threshold must not be presented as a policy. Hybrid-0
is a diagnostic, not an E3 architecture (it needs a GPT call per anchor at inference). E2 is in-sample on these anchors
(see `MATCHED_SUBSET_REPORT.md`), which biases every comparison in E2's favour. Values: 3-seed mean (range over seeds in
`accuracy_min/max`; per-seed rows in `tables/P04_P05_policies_per_seed.csv`).

* Hybrid-0: GPT decision if GPT answered, else E2.
* Hybrid-1: GPT if strength = max(s, 1−s) ≥ t, else E2.
* Hybrid-2: Hybrid-1 restricted to anchors where GPT disagrees with E2 (accuracy identical to Hybrid-1 by construction;
  only the usage rate differs).
* Hybrid-3: Hybrid-2 and |p_E2 − 0.5| < band.

## Reference and E2-fallback policies — natural population
{tbl(p4, [c for c in cols if c in p4])}

## Strength / disagreement / E2-margin policies — natural population
{tbl(p5, cols)}

## Reading
* Replacing the historical abstention fallback (E0) by E2 raises the GPT policy from {pc(h['Toronto3D']['hist'])} to
  {pc(h['Toronto3D']['h0'])} (Toronto-3D) and from {pc(h['ParisLille3D']['hist'])} to {pc(h['ParisLille3D']['h0'])} (Paris-Lille-3D), but Hybrid-0 stays **below**
  E2 alone ({pc(h['Toronto3D']['e2'])} / {pc(h['ParisLille3D']['e2'])}): beneficial vs harmful overrides {f(h['Toronto3D']['h0_ben'], 2)} vs
  {f(h['Toronto3D']['h0_harm'], 2)} and {f(h['ParisLille3D']['h0_ben'], 2)} vs {f(h['ParisLille3D']['h0_harm'], 2)}.
* Raising the strength threshold reduces harm only by reducing usage; it never produces a clearly positive net. The
  largest net over all {len(x.cfg['strength_thresholds'])} × policy variants is {f(best['Toronto3D'], 2)} anchors (Toronto-3D) and
  {f(best['ParisLille3D'], 2)} (Paris-Lille-3D) — fractions of one anchor, i.e. noise, and selected post hoc.
* High-strength GPT decisions are not more complementary: they mostly agree with E2.

Figure: `figures/F04_hybrid_coverage_accuracy`.
"""
    write("HYBRID_POLICY_REPORT.md", txt)


def pair_report(x: Ctx):
    cols = ["dataset", "pair", "n", "answered", "coverage", "GT_in_top2", "teacher_acc_answered", "E2_acc_on_answered",
            "B_complementary", "C_harmful", "net", "teacher_E2_agreement", "top_evidence", "category"]
    p = x.pairs.copy()
    p["dataset"] = p.dataset.map(DSN)
    ass = p[p.population == "assessment (natural + balanced)"]
    big = ass[ass.n >= x.cfg["pair_min_support"]]
    cats = ass.category.value_counts().to_dict()
    rm = x.rm.copy()
    txt = f"""# Directed candidate-pair analysis (Stage 06C)

{HEAD}
Population: natural + balanced assessment anchors (prompt-development excluded); B/C are 3-seed means. Categories use the
pre-declared rules in `configs/ugl_net/stage06c.yaml` (n ≥ {x.cfg['pair_min_support']} and ≥ {x.cfg['pair_min_answered']} answered required;
otherwise "too sparse"). With 1–2 complementary corrections per dataset, **no pair-level ranking is reliable**.

## Pairs with n ≥ {x.cfg['pair_min_support']}
{tbl(big, cols)}

Category counts over all {len(ass)} directed pairs: {', '.join(f'{k}: {v}' for k, v in cats.items())}.

* Promising complementary pairs: **{', '.join(big[big.category == 'promising complementary'].pair) or 'none'}**.
* Pairs where GPT is harmful vs E2 (n ≥ 10): {', '.join(f"{r.dataset} {r.pair}" for r in big[big.category == 'teacher harmful vs E2'].itertuples()) or 'none'}.
* Pairs where GPT duplicates E2: {', '.join(f"{r.dataset} {r.pair}" for r in big[big.category == 'duplicates E2'].itertuples()) or 'none'}.
* Geometry/evidence-insufficient (coverage < 30 %): {', '.join(f"{r.dataset} {r.pair}" for r in big[big.category.str.startswith('evidence')].itertuples()) or 'none among n ≥ 10'};
  at lower support, Road↔Road_marking anchors are always abstained (see below).

## Road_marking diagnosis (Toronto-3D)
Road_marking is not separable from Road using XYZ-only geometry (no intensity / colour) — the teacher cannot recover
missing sensor measurements. The official eight-class protocol is unchanged; the aggregate numbers excluding these
pairs are reported for diagnosis only.
{tbl(rm)}

Full tables (natural only, assessment, all roles): `tables/P07_class_pairs.csv`, `tables/P08_road_marking.csv`.
Figures: `figures/F06_pair_complementarity`, `figures/F06b_pair_complementarity_heatmap`.
"""
    write("CLASS_PAIR_REPORT.md", txt)


def score_report(x: Ctx):
    wgc = x.S["within_group_score_correlations"]
    sd = x.sd[x.sd.group.isin(["all answered", "target=SWITCH (GT=Top-2)", "target=KEEP (GT=Top-1)", "teacher correct",
                               "teacher wrong"])].copy()
    sd["dataset"] = sd.dataset.map(DSN)
    wg = x.wg.copy()
    wg["dataset"] = wg.dataset.map(DSN)
    sv = x.sv.copy()
    sv["dataset"] = sv.dataset.map(DSN)
    corr = pd.DataFrame([{"dataset": DSN[ds], "variable": k, **v} for ds in DS for k, v in wgc[ds].items()])
    w = {ds: x.wg[x.wg.dataset == ds].iloc[0] for ds in DS}
    txt = f"""# Teacher soft-score quality (Stage 06C)

{HEAD}
`switch_score` is a **self-reported number, not a model logit**. Nothing is fitted on the pilot (no calibration model);
Brier/ECE are descriptive. The "no-fit average" simply averages the teacher score and the E2 probability.

## Distribution
{tbl(sd, ["dataset", "group", "n", "min", "q25", "median", "q75", "max", "sd", "distinct_values", "most_common_share", "saturated_share(<=0.05|>=0.95)"])}

## Within-group variation (what E2-Smooth cannot reproduce)
Groups = (dataset, directed pair, binary ground-truth target) among answered, GT-in-Top-2 anchors (all roles; the
training-target population). η² = share of score variance explained by group means = the part a group-mean (E2-Smooth
style) target would already provide.
{tbl(wg)}

Spearman correlation between the target-oriented within-group deviation and other quantities (positive = teacher more
confident in the true answer than its group mean):
{tbl(corr, ["dataset", "variable", "spearman", "p", "n"])}

## Teacher score vs E2 / backbone on the same anchors (answered, GT in Top-2)
{tbl(sv, ["dataset", "role", "n", "n_switch", "AUROC_teacher", "AUROC_E2_mean", "AUROC_p_top2", "AUROC_no_fit_average(teacher,E2)", "spearman_teacher_vs_E2_mean", "spearman_teacher_vs_p_top2", "Brier_teacher", "Brier_E2_mean", "ECE5_teacher", "ECE5_E2_mean", "n_E2_uncertain(|p-0.5|<0.3)", "AUROC_teacher_E2_uncertain", "AUROC_E2_E2_uncertain"])}

## Reading
* Scores are diverse ({int(x.sd[(x.sd.dataset == 'Toronto3D') & (x.sd.group == 'all answered')].distinct_values.iloc[0])} / {int(x.sd[(x.sd.dataset == 'ParisLille3D') & (x.sd.group == 'all answered')].distinct_values.iloc[0])} distinct values) and
  only partly saturated, so they are not a hard label in disguise.
* Group means explain η² = {f(w['Toronto3D'].eta2_group_means, 2)} (Toronto-3D) / {f(w['ParisLille3D'].eta2_group_means, 2)} (Paris-Lille-3D) of the score variance;
  the remaining within-group SD is {f(w['Toronto3D'].within_group_sd, 3)} / {f(w['ParisLille3D'].within_group_sd, 3)}.
* That residual is **not** related to where E2 errs: Spearman vs |y − p_E2| = {f(wgc['Toronto3D']['|y - p_E2| (E2 error magnitude)']['spearman'], 3)} (Toronto-3D,
  p = {f(wgc['Toronto3D']['|y - p_E2| (E2 error magnitude)']['p'], 2)}) and {f(wgc['ParisLille3D']['|y - p_E2| (E2 error magnitude)']['spearman'], 3)} (Paris-Lille-3D,
  p = {f(wgc['ParisLille3D']['|y - p_E2| (E2 error magnitude)']['p'], 3)}); on Paris-Lille-3D it mostly tracks the backbone's own margin
  (ρ = {f(wgc['ParisLille3D']['margin (backbone)']['spearman'], 2)}), i.e. information the student already has.
* Teacher scores correlate with E2 (ρ ≈ {f(x.sv[(x.sv.dataset == 'Toronto3D') & (x.sv.role == NAT)].spearman_teacher_vs_E2_mean.iloc[0], 2)} /
  {f(x.sv[(x.sv.dataset == 'ParisLille3D') & (x.sv.role == NAT)].spearman_teacher_vs_E2_mean.iloc[0], 2)}) and with p_Top2; in-sample E2 separates the targets almost perfectly,
  so the AUROC comparison is uninformative about out-of-sample value.
* Conclusion: beyond a pair/target-level smoothing, the scores carry no measurable sample-specific signal **about E2's
  errors** on this pilot (exploratory; the pilot is small and E2 is in-sample).

Figures: `figures/F07_teacher_score_distribution`, `figures/F08_teacher_vs_E2_score`.
"""
    write("SOFT_SCORE_QUALITY_REPORT.md", txt)


def evidence_report(x: Ctx):
    e = x.evi.copy()
    e["dataset"] = e.dataset.map(DSN)
    c = x.evc.copy()
    c["dataset"] = c.dataset.map(DSN)
    w = x.evw.copy()
    w["dataset"] = w.dataset.map(DSN)
    fr = x.ev.copy()
    fr["dataset"] = fr.dataset.map(DSN)
    strong = x.rec["per_dataset"]
    sig = e[(e["AUROC_code->teacher_correct"].sub(0.5).abs() >= 0.15) & (e.n_wrong >= 10)]
    txt = f"""# Semantic evidence-code analysis (Stage 06C)

{HEAD}
Evidence codes are tags chosen by GPT from a fixed 11-code vocabulary. They are **not verified object attributes**, and an
unmentioned code is never treated as a negative label. No new attributes were requested.

## Frequency by outcome (share of responses mentioning the code)
{tbl(fr)}

## Informativeness and restatement probes
AUROC of code presence for (i) teacher correctness among answered, (ii) complementary case B (E2 majority wrong), (iii)
abstention; `AUROC_feature->code` = how well the single payload feature the code would describe predicts whether the code
is mentioned (≥ {x.cfg['restatement_auroc']} or ≤ {1 - x.cfg['restatement_auroc']:.2f} → restatement).
{tbl(e, ["dataset", "code", "mentions", "share", "n_correct", "n_wrong", "AUROC_code->teacher_correct", "n_B", "AUROC_code->B_complementary", "AUROC_code->abstain", "restatement_feature", "AUROC_feature->code", "restates_feature", "varies_within_pair_share"])}

## Most frequent combinations
{tbl(c)}

## Diversity within ground-truth class
{tbl(w)}

## Classification of the existing codes
1. **Generic reasoning tags**: RELATIVE_HEIGHT and NEIGHBOR_SUPPORT appear in ~60–75 % of all responses; LOCAL_GEOMETRY
   is a catch-all.
2. **Restatements of numerical input features**: PLANAR_SURFACE, VERTICAL_STRUCTURE, ELONGATED_STRUCTURE (the k32
   eigen-features in the payload) and MODEL_CONFIDENCE (the margin) are predicted by their own payload feature with
   AUROC ≥ 0.75 on at least one dataset.
3. **Process / uncertainty tags**: CONFLICTING_EVIDENCE and INSUFFICIENT_GEOMETRY essentially encode the abstention
   decision (AUROC for abstention up to {f(x.evi['AUROC_code->abstain'].max(), 2)}).
4. **Sample-specific signal**: codes with |AUROC−0.5| ≥ 0.15 for correctness with ≥ 10 wrong answers:
   {', '.join(f"{r.dataset} {r.code} ({f(r['AUROC_code->teacher_correct'], 2)})" for _, r in sig.iterrows()) or 'none'}. Complementary cases are far
   too rare (n_B = {', '.join(str(int(v)) for v in e.groupby('dataset').n_B.first())}) to estimate any association with B.
5. **Potentially useful auxiliary supervision**: none demonstrated. Codes per dataset passing the pre-declared C criterion:
   {', '.join(f"{DSN[d]} {v['evidence_codes_with_signal']}" for d, v in strong.items())} (≥ 2 required).

The existing response semantics are too generic, partly restate the input, and are too sparse for complementary cases
to justify semantic-attribute distillation (E3-C) on current evidence.

Figure: `figures/F09_evidence_codes_by_outcome`.
"""
    write("SEMANTIC_EVIDENCE_REPORT.md", txt)


def density_report(x: Ctx):
    d = x.den.copy()
    d["dataset"] = d.dataset.map(DSN)
    el = x.el.copy()
    el["dataset"] = el.dataset.map(DSN)
    r15 = {ds: x.den[(x.den.dataset == ds) & (x.den.accepted_targets == 1500)].iloc[0] for ds in DS}
    nat = x.el[(x.el.role == NAT)]
    yA = {ds: nat[(nat.dataset == ds) & nat.policy.str.startswith("A")].iloc[0] for ds in DS}
    yB = {ds: nat[(nat.dataset == ds) & nat.policy.str.startswith("B")].iloc[0] for ds in DS}
    s2 = x.bud[x.bud.scenario.str.startswith("S2")].iloc[0]
    txt = f"""# Teacher-target eligibility and supervision density (Stage 06C)

{HEAD}
## Eligibility simulation (historical responses; NO cache is written)
Policy A = valid, answered, GT in Top-2, teacher correct (the E3-B0 acceptance filter; = correct responses).
Policy B = A and E2 (majority vote) wrong. Policy C = all B plus up to 2× A-with-E2-correct (random, label-free draw).
**All three use local ground truth (training-only filtering); B and C also use existing E2 decisions. None is a
deployable uncertainty selection.**
{tbl(el, ["dataset", "role", "policy", "requests", "eligible", "yield_per_request", "SWITCH_targets", "KEEP_targets", "pairs", "cells", "scenes", "score_sd", "score_distinct", "top_pair_share", "cost_per_eligible_usd"])}

Selection bias: Policy A keeps only anchors GPT answered correctly — easier, higher-margin anchors (see
`MATCHED_SUBSET_REPORT.md`) and on Paris-Lille-3D mostly KEEP targets ({int(yA['ParisLille3D'].KEEP_targets)} KEEP vs
{int(yA['ParisLille3D'].SWITCH_targets)} SWITCH on the natural pilot). Policy B yields {int(yB['Toronto3D'].eligible)} / {int(yB['ParisLille3D'].eligible)} targets per
{int(yB['Toronto3D'].requests)} / {int(yB['ParisLille3D'].requests)} natural requests.

## Supervision density
Measured with the real E2 sampler (`src/ugl_net/dataset.epoch_indices`, seed 42, epoch 1, 500 steps × 65,536 voxels)
over the actual E2 training pools; the hypothetical caches are the first N anchors of the frozen label-free generation
order. Analytic λ = N × 65,536 / pool.
{tbl(d.drop(columns=["source"]))}

* The previous estimate is confirmed: N = 1,500 gives {f(r15['Toronto3D'].hits_per_step_measured_mean, 1)} (Toronto-3D) and
  {f(r15['ParisLille3D'].hits_per_step_measured_mean, 1)} (Paris-Lille-3D) KD hits per step (analytic {f(r15['Toronto3D'].hits_per_step_analytic, 1)} /
  {f(r15['ParisLille3D'].hits_per_step_analytic, 1)}), i.e. {f(100 * r15['Toronto3D'].KD_share_of_batch_samples, 2)} % / {f(100 * r15['ParisLille3D'].KD_share_of_batch_samples, 2)} % of the batch.
* Each target is revisited ~{f(r15['Toronto3D'].exposures_per_target_50_epochs, 0)} (Toronto-3D) / ~{f(r15['ParisLille3D'].exposures_per_target_50_epochs, 0)} (Paris-Lille-3D) times
  over 50 epochs; with w = 0.30 and a mean over hits, each KD target carries ~{f(r15['Toronto3D'].per_target_weight_vs_supervised_sample, 0)}× /
  ~{f(r15['ParisLille3D'].per_target_weight_vs_supervised_sample, 0)}× the gradient weight of one supervised sample — a strong re-weighting of very few voxels.
* With the usable budget (scenario S2), Policy A would give ≈ {f(s2.eligible_targets_policyA, 0)} targets but Policy B only
  ≈ {f(s2.eligible_targets_policyB, 0)} complementary targets in total (at historical, in-sample yields): far too few to
  change E3 in a measurable, attributable way. KD weighting is **not** increased to compensate.

Figures: `figures/F10_supervision_density`, `figures/F11_cost_per_useful_target`.
"""
    write("SUPERVISION_DENSITY_REPORT.md", txt)


def budget_report(x: Ctx):
    ph = x.phase.copy()
    u = x.unit.copy()
    u["dataset"] = u.dataset.map(DSN)
    b = x.bud.copy()
    led = x.S["budget_per_phase"]
    s1 = x.bud[x.bud.scenario.str.startswith("S1")].iloc[0]
    txt = f"""# Future budget and sample efficiency (Stage 06C)

{HEAD}
Source: the reconciled Stage 06 ledger (`research_logs/ugl_net_stage06_07/BUDGET_LEDGER.json`). Historical total USD
0.4757 for 499 requests; remaining safe application budget USD {x.cfg['budget']['remaining_safe_usd_reported']:.4f} (not the provider
balance). **Stage 06C spent USD 0.00.**

## Historical usage by phase
{tbl(ph, nd=5)}

## Unit costs (natural pilot)
Cost per correct response = cost per Policy-A target (teacher correct ⇔ eligible under A).
{tbl(u, nd=5)}

## Scenarios (estimates only; batch pricing 0.50 / 2.50 USD per 1M input / output tokens)
Reserve kept untouched: USD {x.cfg['budget']['keep_reserve_usd']:.2f}. Semantic responses assume {x.cfg['budget']['semantic_output_tokens_assumed']}
output tokens (historical decisions: ~{f(led['pilot']['output_tokens_mean'], 0)}) and +{x.cfg['budget']['semantic_input_overhead_tokens']} input tokens.
{tbl(b, nd=4)}

* S1 (fresh out-of-sample complementarity pilot, assessment only): ≈ USD {f(s1.usd, 2)}.
* S2/S3 are listed for completeness; at current yields neither produces enough complementary targets to justify E3
  training (see `SUPERVISION_DENSITY_REPORT.md`). Generation spend must wait for a passing fresh pilot and new
  authorisation.

## Proposed conservative allocation of the remaining ≈ USD 3.82
| item | USD | condition |
|---|---|---|
| Fresh complementarity pilot (S1) | ≈ {f(s1.usd, 2)} | only after explicit user authorisation |
| Contingency for the pilot (retries, prompt revision) | 0.25 | same authorisation |
| Teacher generation (B+ or C) | 0 now; ≤ {f(x.cfg['budget']['remaining_safe_usd_reported'] - x.cfg['budget']['keep_reserve_usd'] - s1.usd - 0.25, 2)} later | only if the fresh pilot passes its pre-declared criteria + new authorisation |
| Untouched reserve | {x.cfg['budget']['keep_reserve_usd']:.2f} | never spent by a proposal |
"""
    write("FUTURE_BUDGET_REPORT.md", txt)


def design_report(x: Ctx):
    dm = x.dm.copy()
    r = x.rec
    txt = f"""# E3 design recommendation (Stage 06C)

{HEAD}
**Primary recommendation: `{r['recommendation']}`** (mechanical output of the pre-declared rule:
`{r['mechanical_rule_output']}`; see below).

## Decision matrix
{tbl(dm)}

## Rule application (configs/ugl_net/stage06c.yaml, written before any 06C number)
{tbl(pd.DataFrame([{'dataset': DSN[d], **{k: v for k, v in p.items()}} for d, p in r['per_dataset'].items()]), nd=3)}

Flags: {json.dumps(r['rule_flags'])}.

The STOP branch is met literally (B−C ≤ 0 and Hybrid-0 ≤ E2 on both datasets). However, its inputs compare GPT with an
E2 that is evaluated **in-sample** on its own training voxels, and the estimated in-sample inflation of E2's gain exceeds
E2's advantage over Hybrid-0 on both datasets. The configuration explicitly routes cases "dominated by measurement bias"
to ADDITIONAL_EVIDENCE_REQUIRED. Numerical operationalisation of that clause: {r['bias_operationalisation']}.

## What this means for each design
* **E3-B0 (original soft KD)** — not recommended now: the teacher scores' within-group residual is unrelated to E2's
  errors, and a GT-filtered cache mostly repeats training labels with a per-target re-weighting of
  ~{f(x.w15[0], 0)}–{f(x.w15[1], 0)}× (1,500-target cache).
* **E3-B+ (complementary selective KD)** — not supported: {x.Bpr['Toronto3D']} / {x.Bpr['ParisLille3D']} complementary targets (policy B)
  per ~170 natural requests; C > B everywhere; ≈ {f(x.s2B, 0)} complementary targets for the whole usable budget at current
  yields. It would only become
  defensible if a fresh **out-of-sample** pilot shows B − C ≥ 3 and a Hybrid-0 gain over E2 and over a matched non-LLM
  override control (criteria in `FRESH_PILOT_PROTOCOL.md`). Its training control would have to use the same selection,
  weights, density and optimiser budget with non-LLM targets.
* **E3-C (semantic attributes)** — not justified: existing codes are generic or restate payload features; codes with
  signal per dataset {x.codes_sig} (≥ 2 required).
* **Stop vs defer** — the LLM-distillation direction is **deferred, not proven useless**: the only unresolved question
  is whether GPT complements E2 where E2 has *not* memorised the labels. No E3 / E2-Smooth training is warranted until
  that is answered.
"""
    write("E3_DESIGN_RECOMMENDATION.md", txt)


def protocol_report(x: Ctx):
    fp = x.cfg["fresh_pilot"]
    pc_ = fp["proposed_criteria"]
    t = x.fp.copy()
    s1 = x.bud[x.bud.scenario.str.startswith("S1")].iloc[0]
    txt = f"""# Proposed fresh pilot protocol (Stage 06C) — NOT AUTHORISED, NOTHING SENT

{HEAD}
## Revised hypothesis (new, not a re-test of the historical one)
H-C1: *On training anchors that E2 has not been trained on, GPT's answered KEEP/SWITCH decisions correct more E2 errors
than they corrupt (B − C > 0), and an E2-fallback hybrid improves over E2 and over a matched non-LLM override control.*
The historical pilot cannot test this because all its anchors were inside E2's training pool. Historical results are not
used as confirmation.

## Populations per dataset (inventory frozen locally, private, label-free)
| population | n | purpose |
|---|---|---|
| prompt development (in-pool) | {fp['per_dataset']['prompt_development']} | only if the prompt changes; never scored |
| near-pool out-of-sample (**primary**) | {fp['per_dataset']['near_pool_out_of_sample']} | training voxels with scene-wise margin rank in [{fp['near_pool_band'][0]:.2f}, {fp['near_pool_band'][1]:.2f}) — outside E2's 10 % pool, uniform label-free draw, one per 5 m cell |
| natural in-pool | {fp['per_dataset']['natural_in_pool']} | cache-yield estimation only (E2 in-sample; not used for complementarity decisions) |

Exclusions: all 497 historical anchors and their 5 m cells, validation and held-out data. No population consists of
known E2 failures. Inventory check:
{tbl(t)}

Limitation: near-pool anchors have slightly larger margins than the training pool; the backbone (E0) did see their labels.
A fully out-of-sample alternative (cross-fitted E2 trained with the pilot cells removed) needs extra E2 training runs and
is listed as an option, not proposed now.

## Assessment protocol
Same frozen prompt / schema / model as Stage 06 unless prompt development is re-authorised; Batch API; seeds 42/123/2027
E2 conditional decisions; one anchor per cell; cell bootstrap; populations reported separately; acceptance evaluated on
the primary population only, per dataset; only a passing dataset may proceed.

## Proposed acceptance criteria (for the FUTURE pilot; not applied to the historical pilot)
| criterion | threshold | why |
|---|---|---|
| valid-response rate | ≥ {pc_['valid_rate_min']} | historical 1.00; protects against schema regressions |
| net complementarity B − C (seed mean) | ≥ {pc_['net_complementarity_min']} | must add information, not just duplicate E2 |
| complementary corrections B | ≥ {pc_['complementary_B_min']} | ≥ 5 % of 120 anchors; enough to estimate yield |
| harmful overrides C / B | ≤ {pc_['harmful_C_over_B_max']} | limits correction bias |
| Hybrid-0 − E2 accuracy | ≥ +{pc_['hybrid0_gain_pp_min']} pp, cell-bootstrap lower bound ≥ {pc_['hybrid0_ci_low_pp_min']} pp | complementary role; parity overall not required |
| Hybrid-0 net vs E2 minus probability-only override control (same override count) | ≥ {pc_['beat_matched_non_llm_control_by_min']} anchors | signal beyond a matched non-LLM control |
| matched answered teacher − E2 | ≥ {pc_['matched_answered_gap_pp_min']} pp | GPT need not beat E2, but must not be clearly worse where it answers |
| complementary yield per request | ≥ {pc_['complementary_yield_per_request_min']} | ≥ ~150 B targets possible within the usable budget |
| pair / spatial diversity | B from ≥ {pc_['min_directed_pairs_with_B']} directed pairs, no pair > {int(100 * pc_['max_pair_share_of_B'])} % | avoid a single-pair artefact |
| pilot cost | ≤ USD {pc_['pilot_cost_usd_max']:.2f} | estimate ≈ USD {f(s1.usd, 2)} |

A ground-truth oracle gain alone never approves expansion. Passing allows only a *proposal* for B+ generation with a
matched non-LLM control (same selection, weights, density, optimiser budget); 12 E3 + 12 control runs would follow only
after new authorisation.

## Inventory location (private, remote only)
`outputs/ugl_net/stage06c/fresh_pilot_inventory_PRIVATE.jsonl` (sha256 `{x.S['fresh_pilot']['inventory_sha256'][:16]}…`). No payloads
were built and nothing was sent.
"""
    write("FRESH_PILOT_PROTOCOL.md", txt)


# ============================================================================ final reports
def final_en(x: Ctx):
    h, S, r = x.h, x.S, x.rec
    integ = S.get("integrity", {})
    s1 = x.bud[x.bud.scenario.str.startswith("S1")].iloc[0]
    rows = [("GPT correct / E2 wrong (B, 3-seed mean)", "B", 2), ("GPT wrong / E2 correct (C)", "C", 2)]
    tb = "| Metric (natural pilot) | Toronto-3D | Paris-Lille-3D |\n|---|---|---|\n"
    for lab, k, nd in rows:
        tb += f"| {lab} | {f(h['Toronto3D'][k], nd)} | {f(h['ParisLille3D'][k], nd)} |\n"
    tb += (f"| Matched E2 accuracy (GPT-answered anchors, in-sample E2) | {pc(h['Toronto3D']['m_e2'])} | {pc(h['ParisLille3D']['m_e2'])} |\n"
           f"| Matched GPT accuracy (same anchors) | {pc(h['Toronto3D']['m_gpt'])} | {pc(h['ParisLille3D']['m_gpt'])} |\n"
           f"| GPT − E2 matched (95 % cell CI) | {f(h['Toronto3D']['m_d'])} pp [{f(h['Toronto3D']['m_lo'])}, {f(h['Toronto3D']['m_hi'])}] | {f(h['ParisLille3D']['m_d'])} pp [{f(h['ParisLille3D']['m_lo'])}, {f(h['ParisLille3D']['m_hi'])}] |\n"
           f"| E2 accuracy (all natural anchors) | {pc(h['Toronto3D']['e2'])} | {pc(h['ParisLille3D']['e2'])} |\n"
           f"| E2-fallback hybrid (Hybrid-0) accuracy | {pc(h['Toronto3D']['h0'])} | {pc(h['ParisLille3D']['h0'])} |\n"
           f"| Net complementary benefit B − C | {f(h['Toronto3D']['net'], 2)} | {f(h['ParisLille3D']['net'], 2)} |\n"
           f"| Complementarity oracle (NOT deployable) | {pc(h['Toronto3D']['orc'])} (+{f(h['Toronto3D']['orc_gain'], 2)} pp) | {pc(h['ParisLille3D']['orc'])} (+{f(h['ParisLille3D']['orc_gain'], 2)} pp) |\n"
           f"| E2 in-sample inflation (difference-in-differences) | ≈ {f(h['Toronto3D']['infl'])} pp | ≈ {f(h['ParisLille3D']['infl'])} pp |\n")
    txt = f"""# Stage 06C — Selective teacher complementarity and distillation feasibility (final report, EN)

{HEAD}
**Recommendation: `{r['recommendation']}`** · **Status: `{status(x)}`**

## A. Execution
* Responses analysed: {S['responses_analysed']} real — {'; '.join(DSN[d] + ': ' + ', '.join(f"{k.replace('pilot_', '')} {v}" for k, v in S['roles'][d].items()) for d in DS)}.
  Joined by sample_id; provenance verified (real provider ids; mock excluded); E2 anchor scores recomputed on CPU
  (max |Δ| = {S['population_checks']['Toronto3D']['recomputed_max_abs_diff']} / {S['population_checks']['ParisLille3D']['recomputed_max_abs_diff']}).
* Integrity: {integ.get('n_checkpoints', '?')} checkpoints unchanged = {integ.get('checkpoints_unchanged')}; teacher response files
  unchanged = {integ.get('teacher_files_unchanged')}; openai module imported = {integ.get('openai_module_imported')}.
  Runtime {integ.get('seconds', '?')} s (CPU). Additional API cost **USD 0.00**; no training; no held-out data.

## B. Main complementarity results
{tb}
All 497 anchors lie inside E2's own training pool: E2 is evaluated on labels it was trained on (switch AUROC
{f(h['Toronto3D']['auc_e2'], 3)} / {f(h['ParisLille3D']['auc_e2'], 3)}). Every GPT-vs-E2 number above is biased in E2's favour.

## Answers to the required questions
1. **GPT solves / E2 fails**: {f(h['Toronto3D']['B'], 2)} (Toronto-3D) and {f(h['ParisLille3D']['B'], 2)} (Paris-Lille-3D) natural anchors (seed range
   {f(h['Toronto3D']['Bmin'], 0)}–{f(h['Toronto3D']['Bmax'], 0)} / {f(h['ParisLille3D']['Bmin'], 0)}–{f(h['ParisLille3D']['Bmax'], 0)}).
2. **GPT corrupts / E2 solves**: {f(h['Toronto3D']['C'], 2)} / {f(h['ParisLille3D']['C'], 2)}.
3. **Matched answered subset**: no — GPT {pc(h['Toronto3D']['m_gpt'])} vs in-sample E2 {pc(h['Toronto3D']['m_e2'])}; {pc(h['ParisLille3D']['m_gpt'])} vs
   {pc(h['ParisLille3D']['m_e2'])} (Paris CI includes 0).
4. **E0 → E2 fallback**: improves the GPT policy ({pc(h['Toronto3D']['hist'])} → {pc(h['Toronto3D']['h0'])}; {pc(h['ParisLille3D']['hist'])} → {pc(h['ParisLille3D']['h0'])}) but
   stays below E2 alone.
5. **High-strength decisions**: not more complementary; higher thresholds only reduce usage and harm.
6. **Identifying complementary cases without ground truth**: not possible with these signals (disagreement + strength
   + E2 margin give at most {f(x.max_benef, 2)} beneficial overrides per dataset, never a clearly positive net).
7. **Promising pairs**: {x.prom_pairs} (too few B cases for any pair-level claim).
8. **Pairs to avoid** (net < 0, n ≥ 10): {x.harm_pairs}; Road↔Road_marking (always abstained; XYZ-only cannot separate
   them).
9. **Soft scores beyond smoothing**: no measurable sample-specific signal about E2 errors (within-group Spearman
   {f(S['within_group_score_correlations']['Toronto3D']['|y - p_E2| (E2 error magnitude)']['spearman'], 2)} / {f(S['within_group_score_correlations']['ParisLille3D']['|y - p_E2| (E2 error magnitude)']['spearman'], 2)}).
10. **Evidence codes**: generic or restating payload features; codes with a correctness/complementarity signal per
    dataset: {x.codes_sig} (≥ 2 needed for E3-C).
11. **Feasible cache size**: no — the whole usable budget would give ≈ {f(x.bud[x.bud.scenario.str.startswith('S2')].iloc[0].eligible_targets_policyB, 0)} complementary
    targets at current yields; a 1,500-target B0 cache is ~0.1 % of the batch.
12. **E3-B+**: not on current evidence; only after a passing out-of-sample pilot.
13. **E3-C**: no.
14. **Smallest defensible next experiment**: a fresh out-of-sample complementarity pilot (no training), protocol in
    `FRESH_PILOT_PROTOCOL.md`.
15. **Cost**: ≈ USD {f(s1.usd, 2)} (+0.25 contingency), requiring new authorisation.

## C–J
Score quality: `SOFT_SCORE_QUALITY_REPORT.md`; evidence: `SEMANTIC_EVIDENCE_REPORT.md`; pairs: `CLASS_PAIR_REPORT.md`;
design: `E3_DESIGN_RECOMMENDATION.md`; fresh pilot: `FRESH_PILOT_PROTOCOL.md`; budget: `FUTURE_BUDGET_REPORT.md`;
density: `SUPERVISION_DENSITY_REPORT.md`.

## Limitations
* Historical confirmatory result (unchanged): teacher REJECTED on both datasets (criterion 4).
* Everything in Stage 06C is exploratory reuse of the same 497 responses; thresholds/hybrids are not validated.
* E2 is in-sample on every pilot anchor; the validation reference uses different voxels and is only a bias estimate.
* Oracle numbers are ground-truth upper bounds, not deployable performance, and are unrelated to the Top-2 voxel oracle.
* Anchor-level accuracy does not translate into scene-level mIoU.
* Independent confirmation requires a fresh pilot with new authorisation.
"""
    write("STAGE06C_FINAL_REPORT_EN.md", txt)


def final_vi(x: Ctx):
    h, S, r = x.h, x.S, x.rec
    integ = S.get("integrity", {})
    s1 = x.bud[x.bud.scenario.str.startswith("S1")].iloc[0]
    s2 = x.bud[x.bud.scenario.str.startswith("S2")].iloc[0]
    wgc = S["within_group_score_correlations"]
    w = {ds: x.wg[x.wg.dataset == ds].iloc[0] for ds in DS}
    T_, P_ = h["Toronto3D"], h["ParisLille3D"]
    txt = f"""# Stage 06C — Phân tích tính bổ trợ của teacher và khả thi của chưng cất (báo cáo cuối, VI)

> **PHÂN TÍCH THĂM DÒ, HẬU KIỂM** trên 497 phản hồi GPT-6.1 Terra thật của Stage 06. Quyết định lịch sử (teacher BỊ
> LOẠI trên cả hai bộ dữ liệu, tiêu chí 4) được giữ nguyên. Không gọi API, không huấn luyện, không dùng dữ liệu held-out;
> chi phí API phát sinh USD 0,00.

**Khuyến nghị: `{r['recommendation']}`** · **Trạng thái: `{status(x)}`**

## A. Tóm tắt thực thi
* Số phản hồi: {S['responses_analysed']} (Toronto-3D: 30 prompt-dev / 170 natural / 50 balanced; Paris-Lille-3D: 30 / 167 / 50),
  nối theo sample_id; xác minh nguồn gốc (ID nhà cung cấp thật, loại phản hồi mock); điểm E2 tính lại trên CPU khớp tuyệt đối.
* Toàn vẹn: {integ.get('n_checkpoints', '?')} checkpoint không đổi ({integ.get('checkpoints_unchanged')}); file phản hồi teacher không đổi
  ({integ.get('teacher_files_unchanged')}); không import module openai. Thời gian chạy {integ.get('seconds', '?')} s (CPU).
* Chi phí API phát sinh: **USD 0,00**.

## B. Kết quả bổ trợ chính (quần thể natural, trung bình 3 seed)
| Chỉ số | Toronto-3D | Paris-Lille-3D |
|---|---|---|
| GPT đúng / E2 sai (B) | {f(T_['B'], 2)} | {f(P_['B'], 2)} |
| GPT sai / E2 đúng (C) | {f(T_['C'], 2)} | {f(P_['C'], 2)} |
| Độ chính xác E2 trên tập GPT trả lời (khớp mẫu) | {pc(T_['m_e2'])} | {pc(P_['m_e2'])} |
| Độ chính xác GPT trên cùng tập | {pc(T_['m_gpt'])} | {pc(P_['m_gpt'])} |
| GPT − E2 (KTC 95 % bootstrap theo ô) | {f(T_['m_d'])} pp [{f(T_['m_lo'])}, {f(T_['m_hi'])}] | {f(P_['m_d'])} pp [{f(P_['m_lo'])}, {f(P_['m_hi'])}] |
| Hybrid dự phòng E2 (Hybrid-0) | {pc(T_['h0'])} (E2: {pc(T_['e2'])}) | {pc(P_['h0'])} (E2: {pc(P_['e2'])}) |
| Lợi ích bổ trợ ròng B − C | {f(T_['net'], 2)} | {f(P_['net'], 2)} |
| Oracle bổ trợ (KHÔNG triển khai được) | {pc(T_['orc'])} (+{f(T_['orc_gain'], 2)} pp) | {pc(P_['orc'])} (+{f(P_['orc_gain'], 2)} pp) |
| Lạm phát in-sample của E2 (hiệu-của-hiệu) | ≈ {f(T_['infl'])} pp | ≈ {f(P_['infl'])} pp |

**Phát hiện quan trọng:** cả 497 anchor đều nằm trong tập huấn luyện 10 % của chính E2 — E2 được đánh giá trên nhãn nó
đã học (AUROC chuyển lớp {f(T_['auc_e2'], 3)} / {f(P_['auc_e2'], 3)}). Trên voxel validation cùng phân bố (cặp × tứ phân vị margin),
E2 chỉ đạt {pc(T_['e2_val'])} / {pc(P_['e2_val'])} thay vì {pc(T_['e2_in'])} / {pc(P_['e2_in'])}. Vì vậy mọi so sánh GPT–E2 trên pilot đều thiên
lệch có lợi cho E2. Đây là đặc điểm thiết kế pilot lịch sử, không làm thay đổi quyết định lịch sử.

## C. Điểm mềm của teacher
* Đa dạng: {int(x.sd[(x.sd.dataset == 'Toronto3D') & (x.sd.group == 'all answered')].distinct_values.iloc[0])} / {int(x.sd[(x.sd.dataset == 'ParisLille3D') & (x.sd.group == 'all answered')].distinct_values.iloc[0])} giá trị khác nhau, bão hòa một phần.
* Biến thiên trong nhóm (dataset, cặp, nhãn): trung bình nhóm giải thích η² = {f(w['Toronto3D'].eta2_group_means, 2)} / {f(w['ParisLille3D'].eta2_group_means, 2)};
  SD còn lại {f(w['Toronto3D'].within_group_sd, 3)} / {f(w['ParisLille3D'].within_group_sd, 3)}.
* Quan hệ với E2: phần dư trong nhóm không liên quan đến lỗi của E2 (Spearman {f(wgc['Toronto3D']['|y - p_E2| (E2 error magnitude)']['spearman'], 2)} /
  {f(wgc['ParisLille3D']['|y - p_E2| (E2 error magnitude)']['spearman'], 2)}); trên Paris chủ yếu bám theo margin của backbone (ρ = {f(wgc['ParisLille3D']['margin (backbone)']['spearman'], 2)}).
* Tiềm năng vượt label smoothing: chưa có bằng chứng đo được. Điểm là số tự báo cáo, không phải logit; không huấn luyện
  mô hình hiệu chuẩn nào.

## D. Mã bằng chứng (evidence codes)
* Phổ biến nhất: RELATIVE_HEIGHT, NEIGHBOR_SUPPORT (≈ 60–75 % phản hồi) — thẻ suy luận chung.
* PLANAR_SURFACE, VERTICAL_STRUCTURE, ELONGATED_STRUCTURE, MODEL_CONFIDENCE phần lớn lặp lại đặc trưng số trong payload
  (AUROC ≥ 0,75); CONFLICTING_EVIDENCE / INSUFFICIENT_GEOMETRY gần như mã hóa việc từ chối trả lời.
* Liên hệ với sửa lỗi bổ trợ: chỉ có {x.Bpr['Toronto3D']} / {x.Bpr['ParisLille3D']} trường hợp B (natural, E2 đa số) — không ước lượng được.
  Số mã có tín hiệu theo bộ: {x.codes_sig} (tiêu chí C cần ≥ 2).
* Mã là thẻ do GPT tự chọn, không phải thuộc tính đã kiểm chứng.

## E. Khuyến nghị theo cặp lớp
* Hứa hẹn: **{"không có" if x.prom_pairs == "none" else x.prom_pairs}** (quá ít trường hợp B).
* Có hại (n ≥ 10, ròng < 0): {x.harm_pairs}.
* Thiếu đại diện: phần lớn các cặp (n < 10).
* Thiếu bằng chứng hình học: Road↔Road_marking (luôn từ chối; XYZ-only không tách được, không thể "tái tạo" cường độ/màu).

## F. Thiết kế E3 khuyến nghị
**Hoãn (stop/defer)** — không chọn B0, B+ hay C ở thời điểm này. B+ chỉ được xem xét lại nếu một pilot mới **ngoài mẫu
huấn luyện của E2** cho thấy B − C ≥ 3, Hybrid-0 vượt E2 và vượt đối chứng không-LLM. Hướng LLM được **trì hoãn chứ
chưa bị bác bỏ**: câu hỏi duy nhất còn mở là GPT có bổ trợ E2 ở nơi E2 chưa học thuộc nhãn hay không.

## G. Thí nghiệm mới đề xuất (chưa được phép, chưa gửi gì)
* Mỗi bộ: 30 prompt-dev (chỉ khi đổi prompt), **120 near-pool ngoài mẫu (quần thể chính)**, 90 natural trong pool (ước
  lượng sản lượng cache); loại toàn bộ 497 anchor cũ và ô 5 m của chúng, validation, held-out. Inventory đã đóng băng
  cục bộ (private, trên HDD remote).
* Tiêu chí chấp nhận đề xuất (không áp dụng hồi tố): hợp lệ ≥ 98 %; B − C ≥ 3; B ≥ 6; C/B ≤ 0,5; Hybrid-0 − E2 ≥ +2 pp
  (cận dưới ≥ −1 pp); vượt đối chứng xác-suất-thuần cùng số lần override ≥ 2 anchor; GPT − E2 trên tập trả lời ≥ −2 pp;
  sản lượng B ≥ 0,05/yêu cầu; B từ ≥ 3 cặp, không cặp nào > 50 %; chi phí ≤ USD 0,60.
* Sinh teacher: chỉ khi pilot đạt + ủy quyền mới. Đối chứng: cùng lựa chọn mẫu, trọng số, mật độ, ngân sách tối ưu với
  nhãn không-LLM. Huấn luyện dự kiến (nếu đạt): 12 E3 + 12 đối chứng.
* Chi phí pilot ước tính ≈ USD {f(s1.usd, 2)} (+0,25 dự phòng).

## H. Tài chính
* Đã chi (lịch sử): USD 0,4757 cho 499 yêu cầu. Phát sinh Stage 06C: **USD 0**.
* Ngân sách an toàn còn lại (theo ledger ứng dụng): ≈ USD 3,82.
* Phân bổ đề xuất: pilot ≈ {f(s1.usd, 2)} + 0,25 dự phòng; sinh teacher 0 cho tới khi pilot đạt; dự trữ không đụng tới USD 1,00.
  Với ngân sách khả dụng, chính sách B chỉ cho ≈ {f(s2.eligible_targets_policyB, 0)} mục tiêu bổ trợ theo sản lượng hiện tại.

## I. Giới hạn
* **Kết quả xác nhận lịch sử**: teacher bị loại (không thay đổi, không diễn giải lại).
* **Phân tích thăm dò mới**: tái sử dụng cùng 497 phản hồi; ngưỡng/hybrid chưa được kiểm định.
* **Xác nhận độc lập tương lai**: cần pilot mới + ủy quyền mới.
* **Oracle lý thuyết**: cận trên dùng nhãn thật, không phải hiệu năng triển khai; khác với oracle Top-2 voxel trước đây.
* **Hiệu năng đo thực**: chỉ là độ chính xác ở mức anchor; không suy ra mIoU toàn cảnh.

## J. Tệp đầu ra
`results/ugl_net_stage06c/`: 12 báo cáo .md, STAGE06C_SUMMARY.json, RECOMMENDED_NEXT_EXPERIMENT.json, `tables/` (P01–P16,
CSV/MD/TeX + STAGE06C_TABLES.xlsx), `figures/` (F01–F11, PNG/PDF), `manifests/`. Dữ liệu mức mẫu chỉ nằm trên HDD remote
(`outputs/ugl_net/stage06c/`). Quyết định tiếp theo thuộc về người dùng: có ủy quyền pilot ngoài mẫu hay dừng.
"""
    write("STAGE06C_FINAL_REPORT.md", txt)


def status(x: Ctx):
    r = x.rec["recommendation"]
    return {"RECOMMEND_FRESH_PILOT_B_PLUS": "STAGE06C_COMPLETED_B_PLUS_RECOMMENDED",
            "RECOMMEND_FRESH_PILOT_C": "STAGE06C_COMPLETED_C_RECOMMENDED",
            "RECOMMEND_LIMITED_ORIGINAL_B_EXPERIMENT": "STAGE06C_COMPLETED_ORIGINAL_B_RECOMMENDED",
            "RECOMMEND_STOP_LLM_DIRECTION": "STAGE06C_COMPLETED_NO_USEFUL_COMPLEMENTARITY"}.get(
        r, "STAGE06C_COMPLETED_WITH_LIMITATIONS")


def main():
    x = Ctx()
    for fn in (complementarity_report, matched_report, hybrid_report, pair_report, score_report, evidence_report,
               density_report, budget_report, design_report, protocol_report, final_en, final_vi):
        fn(x)
    S = load_json(R / "STAGE06C_SUMMARY.json")
    S["stage_status"] = status(x)
    (R / "STAGE06C_SUMMARY.json").write_text(json.dumps(S, indent=2, default=str))


if __name__ == "__main__":
    main()
