"""AUDIT job: provenance and equivalence of every reused head, hashes of historical inputs, stopping-rule replay,
HISTORICAL_ARTIFACT_AUDIT.md, plus the prompt / prior-bank / configuration documents (src/stage12/docs.py)."""
from __future__ import annotations

import math

import numpy as np

from src.stage12.common import (ARCH, CONFIGS, DATASETS_, DS_LABEL, FIXED_FAMILY, KNOW, OUT, RES, SEEDS, head_path,
                                load_json, needs_training, now, rel, save_json, sha256_file)
from src.stage12.tables import md_table, write

AUD = RES / "audits"


def reused_heads():
    out = []
    for ds in DATASETS_:
        for s in SEEDS:
            for c in ("A0", "A1hist") + (("A3",) if s == 42 else ()):
                out.append((c, ds, s))
        for m in FIXED_FAMILY:
            out += [(f"{m}__h{h}", ds, 42) for h in SEEDS]
    return out


def historical_files():
    """Every historical input file Stage 12 depends on (hashed before the runs and again by VERIFY)."""
    from src.stage11 import caches as C11
    from src.stage11.common import baseline_ckpt
    from src.stage12.cache import original_normalization
    F = set()
    for c, ds, s in reused_heads():
        d = head_path(c, ds, s)[0]
        F |= {d / "checkpoints" / f"{n}.pth" for n in ("best", "last", "initial")} | {d / "config.yaml", d / "status.json"}
    for ds in DATASETS_:
        F |= {KNOW / k / f"{ds}_bank.json" for k in ("llm", "neutral", "rule")} | {KNOW / "manifests" / f"feature_groups_{ds}.json"}
        for s in SEEDS:
            F |= {baseline_ckpt(ARCH, ds, s), original_normalization(ds, s)}
            for sp in ("validation", "heldout"):
                F |= {C11.feat_dir(ARCH, ds, s, sp) / "manifest.json", C11.sem_dir(ARCH, ds, s, sp) / "manifest.json"}
                F |= set(C11.feat_dir(ARCH, ds, s, sp).glob("*_top3_idx.npy"))
    return sorted(p for p in F if p.exists())


def replay(scores):
    from src.stage12.train import adaptive_training_cfg
    from src.ugl_net.early_stopping import EarlyStopController
    c = EarlyStopController.from_config(adaptive_training_cfg())
    for e, s in enumerate(scores, 1):
        c.update(e, s, numerically_ok=math.isfinite(s))
        if c.finished:
            break
    return c.s


TRAIN_KEYS = ("optimizer", "scheduler", "batch_size", "points_per_sample", "steps_per_epoch", "mixed_precision",
              "gradient_clipping", "loss", "seeds", "min_epochs", "early_stopping")


def head_row(c, ds, s):
    from src.stage08.models import bank_tensor, torch_load
    rd, src = head_path(c, ds, s)
    ck = torch_load(rd / "checkpoints/best.pth")
    la = torch_load(rd / "checkpoints/last.pth")
    cfg = ck["config"]
    cp = cfg["model"].get("cpar", {})
    pp = ck["model"].get("pair_prior")
    bank = "none"
    if pp is not None:
        bank = ",".join(k for k in ("neutral", "rule", "llm") if np.array_equal(bank_tensor(k, ds)[0], pp.cpu().numpy()))
    r = replay(la["controller"]["state"]["scores"])
    return {"config": c, "dataset": DS_LABEL[ds], "backbone_seed": s, "head_seed": int(ck["seed"]), "source": src,
            "experiment": ck["experiment"], "alpha": cp.get("learned_coef"), "gamma": cp.get("prior_coef"), "bank": bank,
            "train_pool": cfg["train_pool"], "selection_budget": cfg["primary_eval"], "threshold": cfg["decision_threshold"],
            "epochs": la["epoch"], "best_epoch": ck["epoch"], "stage12_rule_at_last_epoch": r["stop_reason"] or
            f"NOT_MET (counter {r['since_improve']})", "stop_epoch_stage12_rule": r["epoch"],
            "backbone_sha256": ck["backbone"]["sha256"][:16], "checkpoint_sha256": sha256_file(rd / "checkpoints/best.pth")[:16],
            "path": rel(rd)}, {k: cfg["training"].get(k) for k in TRAIN_KEYS} | {
                "class_def": cfg["model"].get("context_dim"), "code": cfg.get("protocol_code_hash")}


def run_audit(log=print):
    AUD.mkdir(parents=True, exist_ok=True)
    rows, trs = [], {}
    for c, ds, s in reused_heads():
        r, t = head_row(c, ds, s)
        rows.append(r)
        trs[(c, ds, s)] = t
    write("HISTORICAL_HEADS", rows, "Reused historical heads", latex=False)
    ref = trs[("A0", DATASETS_[0], 42)]
    diff = [{"head": k, "field": f, "value": v, "reference": ref[f]} for k, t in trs.items() for f, v in t.items() if v != ref[f]]
    chk = {
        "A0 uses the LLM bank with alpha 0.35 / gamma 0.30": all(r["bank"] == "llm" and (r["alpha"], r["gamma"]) == (0.35, 0.30)
                                                                 for r in rows if r["config"] == "A0"),
        "A1 (Neutral) has a zero prior and otherwise the A0 coefficients": all(r["bank"] == "neutral" and r["alpha"] == 0.35
                                                                              for r in rows if r["config"] == "A1hist"),
        "same optimisation protocol and code hash in every reused head": not diff,
        "one backbone checkpoint per (dataset, backbone seed)": all(
            len({r["backbone_sha256"] for r in rows if r["dataset"] == DS_LABEL[d] and r["backbone_seed"] == s}) == 1
            for d in DATASETS_ for s in SEEDS),
        "Stage 12 stopping rule met by all reused A0 / A3 heads": all("NOT_MET" not in r["stage12_rule_at_last_epoch"]
                                                                      for r in rows if r["config"] in ("A0", "A3"))}
    nm = [f"{r['config']} {r['dataset']} seed {r['backbone_seed']}" for r in rows if "NOT_MET" in r["stage12_rule_at_last_epoch"]]
    exp_nm = ["A1hist Paris-Lille-3D seed 123"]
    chk["only the known A1 head needs a continuation"] = nm == exp_nm
    old = load_json(AUD / "INTEGRITY_BEFORE.json")
    if old is None:                 # written once, before any Stage 12 training
        files = historical_files()
        save_json(AUD / "INTEGRITY_BEFORE.json", {"created": now(), "files": {rel(p): sha256_file(p) for p in files}})
    n = len(load_json(AUD / "INTEGRITY_BEFORE.json")["files"])
    plan = [{"config": c, "description": d["label"], "alpha": d["alpha"], "gamma": d["gamma"], "context": d["context"],
             "prior bank": d["bank"], **{f"{ds[:7]} s{s}": "train" if needs_training(c, ds, s) else
                                         ("-" if c == "R0" else "reuse") for ds in DATASETS_ for s in SEEDS}}
            for c, d in CONFIGS.items()]
    write("REUSE_MAP", plan, "Reuse map of the Stage 12 configurations", latex=False)
    L = ["# Stage 12 - audit of historical artifacts", "", f"Generated {now()} from checkpoints and source code.", "",
         "## Verified re-weighting operation (src/ugl_net/cpar/modulation.py)", "", "```",
         "a      = Linear(32->10)(SiLU(Linear(32->32)([e1 | e2])))        e1, e2 = ordered candidate class embeddings (16-D)",
         "log w  = alpha * (tanh(a) - mean_g tanh(a)) + gamma * P[c1, c2]  P = frozen centred prior, symmetric in (c1, c2)",
         "x_mod  = x_norm * exp(log w)[group(column)]                      6 confidence control columns keep weight 1", "```", "",
         "alpha = `learned_coef` = 0.35, gamma = `prior_coef` = 0.30, beta = 0.05 = scene-wise fraction of lowest-margin voxels "
         "refined at inference (training pool: 10 %). A switch needs P(SWITCH) > 0.5. The gate selects voxels by margin rank; "
         "beta is a budget, not a margin threshold.", "",
         "## Components", "", md_table([
             {"component": "structural features", "implementation": "128-D fp1 output of the frozen PointNet++ MSG, z-scored on the training split, clipped at 8"},
             {"component": "geometric context", "implementation": "36 columns, 8 groups: covariance shape, orientation, extent, density, height (k = 16 / 32, 2 m / 5 m columns)"},
             {"component": "neighbourhood semantic context", "implementation": "2 groups from frozen backbone predictions of neighbours: mean class probabilities, candidate agreement/support"},
             {"component": "confidence controls", "implementation": "6 unmodulated columns: 4 centre-voxel (p1, p2, margin, entropy), 2 neighbourhood (mean entropy, mean margin)"},
             {"component": "context encoder", "implementation": "Linear(D,128)-LayerNorm-ReLU-Linear(128,64)-LayerNorm-ReLU"},
             {"component": "class-pair modulation", "implementation": "PairModulator on ordered class embeddings, 10 group logits, last layer initialised to zero"},
             {"component": "LLM relevance prior", "implementation": "frozen buffer (C, C, 10); identical for (c1,c2) and (c2,c1)"},
             {"component": "binary head", "implementation": "[128 | 64 | 16 | 16] -> 256 -> 128 -> 1, dropout 0.1, bias -2"}]), "",
         "## Equivalences used for reuse", "",
         "- **A1 = E3-CPAR / Neutral**: identical module and training; its prior buffer is exactly zero, so gamma has no effect. A unit test shows bit-identical outputs for gamma = 0.",
         "- **A3 = E2**: with alpha = gamma = 0 all weights are 1; module, parameter count, initial weights and outputs are bit-identical to E2. E2 exists only on backbone seed 42; seeds 123 / 2027 are trained.",
         "- **E1 is not A1**: E1 has no modulation, trains on all voxels and refines all voxels. It keeps its historical name `E1 - Context Refinement (Without LLM)` and exists only on backbone seed 42.",
         "- **A5** and the beta curve reuse the A0 checkpoints and scores (inference only).", "",
         "## Known confound", "", "alpha = 0 with gamma = 0.30 (A2) and gamma = 0 with alpha = 0.35 (A1) are also the end points of the two sensitivity curves; they are trained once and shared.", "",
         "## Checks", ""] + [f"- {'PASS' if v else 'FAIL'}: {k}" for k, v in chk.items()] + ["",
         f"- Heads that had not met the Stage 12 stopping rule at their last epoch: {nm or 'none'}. The A1 head is continued from a copy of its last state; the original is kept.",
         f"- {n} historical input files hashed before training (`audits/INTEGRITY_BEFORE.json`).", "",
         "## Reuse map", "", md_table(plan), "", "## Reused heads", "", md_table(rows), ""]
    (RES / "HISTORICAL_ARTIFACT_AUDIT.md").write_text("\n".join(L), encoding="utf-8")
    save_json(AUD / "AUDIT.json", {"created": now(), "checks": chk, "training_differences": diff, "heads": rows})
    from src.stage12.docs import write_docs
    write_docs(log)
    log(str(chk))
    if not all(chk.values()):
        raise RuntimeError("audit check failed")
