"""Read-only model reconstruction from saved checkpoints (architecture taken from the checkpoint's own config).

Refiners: E1/E2/E2-CrossFit -> UGLNetRefiner; E3/E4 -> CPARRefiner; E5/E6 -> DynamicCPARRefiner. Every buffer
(training-split normalisation, column groups, pair prior) is restored from the checkpoint with strict=True, so the
original normalisation statistics and the frozen prior are used exactly as trained. Models are put in eval mode with
requires_grad=False; nothing is ever written back.
"""
from __future__ import annotations

import numpy as np
import torch
import yaml

from src.stage08.common import BANK_OF, DYNAMIC, OUT_PW, OUT_UGL, STATIC, class_names, load_json, state_hash

KNOW = OUT_UGL / "cpar_knowledge"


def torch_load(path, device="cpu"):
    # project's own checkpoints (pickled dict incl. numpy RNG state) -> weights_only=False; opened read-only
    with open(path, "rb") as f:
        return torch.load(f, map_location=device, weights_only=False)


def arch_family(exp: str) -> str:
    if exp in STATIC:
        return "CPARRefiner"
    if exp in DYNAMIC:
        return "DynamicCPARRefiner"
    if exp in ("E1", "E2", "E2_CrossFit"):
        return "UGLNetRefiner"
    return exp  # baselines: model name


def schema(ds):
    s = load_json(KNOW / "manifests" / f"feature_groups_{ds}.json")
    if s is None:
        raise RuntimeError(f"feature-group schema missing for {ds}")
    return s


def bank_tensor(kind, ds):
    from src.ugl_net.cpar.prior_bank import load_bank, to_tensor
    b = load_bank(KNOW / kind / f"{ds}_bank.json")   # verifies content hash
    return to_tensor(b), b["content_sha256"]


def build_refiner_from_ckpt(ck, device="cpu"):
    exp, ds = ck["experiment"], ck["dataset"]
    C = len(class_names(ds))
    mcfg = ck["config"]["model"]
    ctx_dim = int(ck["ctx_dim"])
    fam = arch_family(exp)
    if fam == "UGLNetRefiner":
        from src.models.ugl_net import build_refiner
        m = build_refiner(C, ctx_dim, mcfg)
    else:
        sch = schema(ds)
        prior = np.zeros((C, C, sch["n_groups"]), np.float32)   # replaced by the checkpoint buffer (strict load)
        if fam == "CPARRefiner":
            from src.ugl_net.cpar.model import build_cpar
            m = build_cpar(C, ctx_dim, mcfg, sch["column_group"], sch["n_groups"], prior, int(ck["seed"]))
        else:
            from src.ugl_net.cpar.dynamic_model import build_dynamic
            m = build_dynamic(C, ctx_dim, mcfg, sch["column_group"], sch["n_groups"], prior, int(ck["seed"]))
    m.load_state_dict(ck["model"], strict=True)
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def knowledge_bank_check(ck):
    """Identify which frozen bank the checkpoint's pair_prior buffer equals; verify the column-group buffer."""
    exp, ds = ck["experiment"], ck["dataset"]
    if exp not in BANK_OF:
        return {"applicable": False}
    sd = ck["model"]
    pp = sd["pair_prior"].float().numpy()
    found = {}
    for kind in ("neutral", "rule", "llm"):
        T, h = bank_tensor(kind, ds)
        found[kind] = {"equal": bool(np.array_equal(T, pp)), "max_abs_diff": float(np.abs(T - pp).max()),
                       "bank_content_sha256": h}
    sch = schema(ds)
    cg_ok = bool(np.array_equal(sd["column_group"].numpy(), np.asarray(sch["column_group"])))
    match = [k for k, v in found.items() if v["equal"]]
    expected = BANK_OF[exp]
    return {"applicable": True, "expected_bank": expected, "matching_banks": match,
            "bank_identity_ok": expected in match, "column_group_ok": cg_ok,
            "bank_content_sha256": found[expected]["bank_content_sha256"], "detail": found,
            "feature_group_schema_sha256": sch["schema_sha256"]}


def baseline_cfg(ds, model):
    return yaml.safe_load(open(OUT_PW / ds / model / "config.yaml"))


def build_baseline_from_ckpt(ds, model, ck, device="cpu"):
    from src.models import build_model
    cfg = baseline_cfg(ds, model)
    m = build_model(model, len(class_names(ds)), cfg["model_cfg"])
    m.load_state_dict(ck["model"], strict=True)
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg


def frozen_hash(model) -> str:
    return state_hash(model.state_dict())
