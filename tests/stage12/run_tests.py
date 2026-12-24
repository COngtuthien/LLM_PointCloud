"""Stage 12 unit tests (own runner; pytest is not installed): python -m tests.stage12.run_tests"""
from __future__ import annotations

import sys
import traceback

import numpy as np
import torch

from src.stage08.models import schema, torch_load
from src.stage12 import common as K
from src.stage12.evaluate import _acc, group_heads
from src.stage12.jobs import build_jobs
from src.stage12.model import build_ablated, kept_columns
from src.ugl_net.cpar.prior_bank import load_bank, shuffled, to_tensor

R = {}


def check(name, cond, detail=""):
    R[name] = bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def seed_all(s):
    torch.manual_seed(s)


def batch(sch, C, n=512):
    g = torch.Generator().manual_seed(0)
    t1 = torch.randint(0, C, (n,), generator=g)
    t2 = (t1 + torch.randint(1, C, (n,), generator=g)) % C
    return torch.randn(n, 128, generator=g), torch.randn(n, sch["n_columns"], generator=g), t1, t2


def mk(ds, context, alpha, gamma, prior, seed=42):
    sch, C = schema(ds), len(K.class_names(ds))
    ck = torch_load(K.stage11_head(ds, 42, "LG") / "checkpoints/best.pth")
    seed_all(seed)
    return build_ablated(C, sch["column_names"], ck["config"]["model"], sch["column_group"], sch["n_groups"], prior,
                         seed, context, alpha, gamma)


def t_models():
    from src.stage08.models import build_refiner_from_ckpt
    for ds in K.DATASETS_:
        sch, C = schema(ds), len(K.class_names(ds))
        b = load_bank(K.KNOW / "llm" / f"{ds}_bank.json")
        P, Z = to_tensor(b), np.zeros((C, C, sch["n_groups"]), np.float32)
        x = batch(sch, C)
        ck = torch_load(K.stage11_head(ds, 42, "LG") / "checkpoints/best.pth")
        ini = torch_load(K.stage11_head(ds, 42, "LG") / "checkpoints/initial.pth")["model"]
        full = mk(ds, "full", K.ALPHA, K.GAMMA, P)
        sd = full.state_dict()
        tr = [k for k in ini if not k.endswith(("_mean", "_std"))]
        check(f"{ds}.full_initial_state_equals_historical", all(torch.equal(sd[k], ini[k].cpu()) for k in tr))
        h = build_refiner_from_ckpt(ck)
        full.load_state_dict({**ck["model"], "ctx_keep": sd["ctx_keep"]}, strict=True)
        full.eval()
        check(f"{ds}.full_forward_equals_historical", torch.equal(full(*x), h(*x)))
        check(f"{ds}.stored_prior_is_llm_bank", np.array_equal(ck["model"]["pair_prior"].cpu().numpy(), P))
        nk = torch_load(K.stage11_head(ds, 42, "NEUTRAL") / "checkpoints/best.pth")
        n = build_refiner_from_ckpt(nk)
        check(f"{ds}.neutral_prior_is_zero", float(nk["model"]["pair_prior"].abs().max()) == 0)
        g0 = mk(ds, "full", K.ALPHA, 0.0, P)
        g0.load_state_dict({**nk["model"], "pair_prior": torch.from_numpy(P), "ctx_keep": sd["ctx_keep"]})
        g0.eval()
        check(f"{ds}.gamma0_equals_neutral_head", torch.equal(g0(*x), n(*x)))
        e2 = torch_load(K.historical_head_dir("E2", ds, 42) / "checkpoints/best.pth")
        m = mk(ds, "full", 0.0, 0.0, P)
        p2 = sum(v.numel() for k, v in e2["model"].items() if not k.endswith(("_mean", "_std")))
        m.load_state_dict({**e2["model"], "pair_prior": torch.from_numpy(P), "ctx_keep": sd["ctx_keep"],
                           "column_group": sd["column_group"]})
        m.eval()
        check(f"{ds}.A3_equals_E2_module", torch.equal(m(*x), build_refiner_from_ckpt(e2)(*x))
              and p2 == sum(q.numel() for q in m.parameters()))
        e2i = torch_load(K.historical_head_dir("E2", ds, 42) / "checkpoints/initial.pth")["model"]
        a3 = mk(ds, "full", 0.0, 0.0, P).state_dict()
        check(f"{ds}.A3_initial_equals_E2_initial", all(torch.equal(a3[k], v.cpu()) for k, v in e2i.items()
                                                        if not k.endswith(("_mean", "_std"))))
        names = sch["column_names"]
        for cx, gone in (("no_geometry", lambda n: n.startswith(("g1", "g3", "col"))),
                         ("no_semantic", lambda n: n.startswith("s"))):
            keep = kept_columns(cx, names)
            check(f"{ds}.{cx}_columns", {names[i] for i in keep} == {n for n in names if not gone(n)}, f"{len(keep)} kept")
            m = mk(ds, cx, K.ALPHA, K.GAMMA, P).eval()
            with torch.no_grad():
                m.head.out.weight.normal_()
            y = x[1].clone()
            y[:, [i for i in range(len(names)) if i not in keep]] = 99.0
            check(f"{ds}.{cx}_ignores_removed", torch.equal(m(*x), m(x[0], y, *x[2:])))
        m = mk(ds, "none", 0, 0, Z).eval()
        with torch.no_grad():
            m.head.out.weight.normal_()
        check(f"{ds}.A4_ignores_context", torch.equal(m(*x), m(x[0], x[1] * 0, *x[2:])))
        s1, s2 = shuffled(b, K.SHUFFLE_SEED), shuffled(b, K.SHUFFLE_SEED)
        rows = lambda q: sorted(tuple(e["ratings"]) for e in q["entries"].values())  # noqa: E731
        ch = sum(s1["entries"][p]["ratings"] != b["entries"][p]["ratings"] for p in b["entries"])
        check(f"{ds}.shuffle_deterministic_same_multiset", s1["content_sha256"] == s2["content_sha256"]
              and rows(s1) == rows(b), f"{ch}/{b['n_pairs']} pairs changed, fixed points {s1['meta']['fixed_points']}")
        check(f"{ds}.prior_symmetric", np.array_equal(P, P.transpose(1, 0, 2)))


def t_accounting():
    rng = np.random.default_rng(0)
    W = rng.integers(0, 5, (4000, 6))
    t1 = rng.integers(0, 6, 4000)
    t2 = (t1 + rng.integers(1, 6, 4000)) % 6
    sw, g = rng.random(4000) < .4, rng.random(4000) < .5
    S = sw & g
    f = np.where(S, t2, t1)
    lab = np.repeat(np.tile(np.arange(6), 4000), W.ravel())         # brute force over individual raw points
    v = np.repeat(np.repeat(np.arange(4000), 6), W.ravel())
    a, b = lab == t1[v], lab == f[v]
    o, per = _acc(W, t1, t2, S, np.ones(4000, bool))
    check("accounting.transitions_match_brute_force", (o["C_to_C"], o["C_to_I"], o["I_to_C"], o["I_to_I"]) ==
          ((a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()))
    check("accounting.coverage", o["top2_covered"] == ((lab == t1[v]) | (lab == t2[v])).sum())
    check("accounting.per_class", all(per[c]["corrected"] == (~a & b & (lab == c)).sum() and
                                      per[c]["introduced"] == (a & ~b & (lab == c)).sum() for c in range(6)))
    og, _ = _acc(W, t1, t2, S, g)
    check("accounting.gate", og["introduced"] == o["introduced"] and og["points"] == g[v].sum())


def t_jobs():
    J = build_jobs()
    ids = [j["id"] for j in J]
    tr = [i for i in ids if i.startswith("TRAIN")]
    check("jobs.unique", len(set(ids)) == len(ids), f"{len(ids)} jobs, {len(tr)} trainings")
    seen = set()
    order = True
    for j in J:
        order &= all(d in seen for d in j["deps"])
        seen.add(j["id"])
    check("jobs.dependencies_precede", order)
    ev = {(ds, s, h) for ds in K.DATASETS_ for s in K.SEEDS for g in ("REUSED", "CORE", "SENS") for h in group_heads(g, ds, s)}
    need = {(ds, s, c) for ds in K.DATASETS_ for s in K.SEEDS for c in K.CONFIGS if c not in ("A5", "R0")}
    check("jobs.every_config_evaluated", need <= ev, str(sorted(need - ev))[:200])
    ok = all(K.needs_training(c, ds, s) == (f"TRAIN|{c}|{ds}|{s}" in ids) for c in K.CONFIGS for ds in K.DATASETS_
             for s in K.SEEDS)
    check("jobs.training_set_matches_registry", ok)
    keys = [(d["alpha"], d["gamma"], d["context"], "zero" if d["gamma"] == 0 else d["bank"]) for c, d in K.CONFIGS.items()
            if c not in ("A5", "R0")]
    check("jobs.no_duplicate_configuration", len(set(keys)) == len(keys))


if __name__ == "__main__":
    for t in (t_accounting, t_jobs, t_models):
        try:
            t()
        except Exception:
            traceback.print_exc()
            R[t.__name__] = False
    print(f"{sum(R.values())}/{len(R)} passed")
    sys.exit(0 if all(R.values()) else 1)
