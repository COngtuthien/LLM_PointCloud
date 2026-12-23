"""Stage 06C — analysis of the evidence codes returned by GPT (descriptive; codes are NOT verified attributes and an
absent code is never treated as a negative label)."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from src.ugl_net.llm_teacher.pilot_evaluation import auroc
from src.ugl_net.llm_teacher.schema import EVIDENCE_CODES


def code_matrix(df: pd.DataFrame) -> pd.DataFrame:
    M = pd.DataFrame(0, index=df.index, columns=list(EVIDENCE_CODES))
    for i, x in df.t_evidence.items():
        for e in json.loads(x):
            M.loc[i, e] = 1
    return M


def frequencies(df: pd.DataFrame) -> pd.DataFrame:
    """Share of responses mentioning each code, by outcome group (B/C use the E2 majority reference)."""
    M = code_matrix(df)
    rows = []
    for ds in sorted(df.dataset.unique()):
        d = df.dataset == ds
        groups = {"all responses": d, "answered": d & df.t_answered, "abstained": d & df.t_abstain,
                  "teacher correct": d & df.t_answered & df.t_correct,
                  "teacher wrong": d & df.t_answered & ~df.t_correct,
                  "B: teacher right, E2 wrong": d & df.t_answered & df.t_correct & ~df.e2ok_maj,
                  "C: teacher wrong, E2 right": d & df.t_answered & ~df.t_correct & df.e2ok_maj}
        for g, m in groups.items():
            n = int(m.sum())
            r = {"dataset": ds, "group": g, "n": n}
            for c in EVIDENCE_CODES:
                r[c] = float(M.loc[m, c].mean()) if n else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def combinations(df: pd.DataFrame, top=8) -> pd.DataFrame:
    rows = []
    for ds, g in df.groupby("dataset"):
        cnt = Counter(tuple(sorted(json.loads(x))) for x in g.t_evidence)
        for combo, n in cnt.most_common(top):
            q = g[g.t_evidence.map(lambda x: tuple(sorted(json.loads(x))) == combo)]
            rows.append({"dataset": ds, "codes": " + ".join(combo), "n": n, "share": n / len(g),
                         "abstain_share": float(q.t_abstain.mean()),
                         "teacher_acc_answered": float(q[q.t_answered].t_correct.mean()) if q.t_answered.any() else np.nan})
        rows.append({"dataset": ds, "codes": "(distinct combinations)", "n": len(cnt), "share": np.nan})
    return pd.DataFrame(rows)


def informativeness(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Per code: does mentioning it separate (i) correct vs wrong answers, (ii) complementary (B) vs other answers,
    (iii) abstention; and is it a restatement of one payload feature (AUROC of that feature for code presence)."""
    M = code_matrix(df)
    fmap = cfg["evidence_feature_map"]
    rows = []
    for ds in sorted(df.dataset.unique()):
        d = df.dataset == ds
        a = d & df.t_answered
        for c in EVIDENCE_CODES:
            x = M.loc[d, c].values.astype(float)
            xa = M.loc[a, c].values.astype(float)
            r = {"dataset": ds, "code": c, "mentions": int(x.sum()), "share": float(x.mean())}
            yc = df.loc[a, "t_correct"].values.astype(bool)
            r["n_correct"], r["n_wrong"] = int(yc.sum()), int((~yc).sum())
            r["AUROC_code->teacher_correct"] = auroc(xa, yc) if xa.sum() and (~yc).sum() and yc.sum() else None
            yb = (df.loc[a, "t_correct"] & ~df.loc[a, "e2ok_maj"]).values.astype(bool)
            r["n_B"] = int(yb.sum())
            r["AUROC_code->B_complementary"] = auroc(xa, yb) if yb.sum() and (~yb).sum() else None
            yab = df.loc[d, "t_abstain"].values.astype(bool)
            r["AUROC_code->abstain"] = auroc(x, yab) if yab.sum() and (~yab).sum() else None
            if c in fmap:
                f = np.array([_get(p, fmap[c]) for p in df.loc[d, "payload"]], float)
                au = auroc(f, x.astype(bool)) if x.sum() and (1 - x).sum() else None
                r["restatement_feature"] = ".".join(fmap[c][1:])
                r["AUROC_feature->code"] = au
                r["restates_feature"] = None if au is None else bool(max(au, 1 - au) >= cfg["restatement_auroc"])
            # within-pair specificity: share of pairs (n>=10) where the code is neither always nor never mentioned
            pv = []
            for _, g in df[d].groupby("pair"):
                if len(g) >= cfg["pair_min_support"]:
                    s = M.loc[g.index, c].mean()
                    pv.append(0 < s < 1)
            r["varies_within_pair_share"] = float(np.mean(pv)) if pv else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def _get(p, path):
    x = p
    for k in path:
        x = x[k]
    return float(x)


def within_class_variation(df: pd.DataFrame) -> pd.DataFrame:
    """Normalised entropy of the evidence-code SET within each ground-truth class (n >= 10): 0 = always the same tags."""
    rows = []
    for (ds, gt), g in df.groupby(["dataset", "gt"]):
        if len(g) < 10:
            continue
        cnt = Counter(tuple(sorted(json.loads(x))) for x in g.t_evidence)
        p = np.array(list(cnt.values()), float) / len(g)
        h = float(-(p * np.log(p)).sum() / np.log(len(g))) if len(cnt) > 1 else 0.0
        rows.append({"dataset": ds, "ground_truth": gt, "n": len(g), "distinct_code_sets": len(cnt),
                     "normalised_entropy": h, "most_common_set": " + ".join(cnt.most_common(1)[0][0]),
                     "most_common_share": cnt.most_common(1)[0][1] / len(g)})
    return pd.DataFrame(rows)
