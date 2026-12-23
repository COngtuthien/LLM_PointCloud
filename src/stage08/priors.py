"""S15b — semantic-prior diagnostics of the static / dynamic CPAR heads (inference only, frozen banks, no API).

Population: voxels inside the primary 5 % uncertainty gate (label-free selection) of the split.
Static  (E3/E4): log w = 0.35 * centre(tanh a(e1, e2)) + 0.30 * prior[c1, c2]   (constant within a candidate pair)
Dynamic (E5/E6): log w = 0.35 * centre(g * tanh a(x, e1, e2)) + 0.30 * centre(g * prior[c1, c2])
Reported: effective group weights exp(log w) (mean per group), learned vs semantic term magnitudes (mean |.|), gate
distribution / saturation (g > 0.9 or g < 0.1), within-pair modulation variation (mean over pairs of the per-pair std of
log w), and ONE predeclared inference-time intervention: the prior buffer replaced by the zero (neutral) prior for the
Rule and LG variants. Interventions are diagnostics only and never replace a model's canonical result.
"""
from __future__ import annotations

import numpy as np
import torch

from src.stage08 import metrics as M
from src.stage08.common import DYNAMIC, STATIC, class_names, op_params
from src.stage08.models import build_refiner_from_ckpt, torch_load

GROUPS = None


@torch.no_grad()
def modulation_terms(model, data, idx, batch=500_000):
    dev = next(model.parameters()).device
    outs = {k: [] for k in ("log_w", "learned", "semantic", "gate")}
    dyn = hasattr(model, "terms")
    for a in range(0, len(idx), batch):
        ii = torch.from_numpy(idx[a:a + batch]).to(data.struct.device)
        s, c = data.struct[ii].to(dev), data.ctx[ii].to(dev)
        t1, t2 = data.top1[ii].to(dev), data.top2[ii].to(dev)
        _, cn = model.normalize(s, c)
        if dyn:
            t = model.terms(cn, t1, t2)
            outs["log_w"].append(t["log_w"].float().cpu())
            outs["learned"].append((model.learned_coef * t["learned"]).float().cpu())
            outs["semantic"].append((model.prior_coef * t["semantic"]).float().cpu())
            outs["gate"].append(t["gate"].float().cpu())
        else:
            e1, e2 = model.head.emb1(t1.long()), model.head.emb2(t2.long())
            aa = model.modulator(e1, e2).float()
            learned = torch.tanh(aa)
            learned = learned - learned.mean(-1, keepdim=True)
            sem = model.pair_prior[t1.long(), t2.long()].float()
            outs["learned"].append((model.learned_coef * learned).cpu())
            outs["semantic"].append((model.prior_coef * sem).cpu())
            outs["log_w"].append((model.learned_coef * learned + model.prior_coef * sem).cpu())
    return {k: torch.cat(v).numpy() if v else None for k, v in outs.items()}


def summarise(terms, top1, top2, group_ids, C):
    lw = terms["log_w"]
    w = np.exp(lw)
    out = {"n_voxels": int(len(lw)),
           "effective_weight_mean": dict(zip(group_ids, w.mean(0).tolist())),
           "effective_weight_std": dict(zip(group_ids, w.std(0).tolist())),
           "log_w_abs_mean": float(np.abs(lw).mean()),
           "learned_term_abs_mean": float(np.abs(terms["learned"]).mean()),
           "semantic_term_abs_mean": float(np.abs(terms["semantic"]).mean())}
    key = top1.astype(np.int64) * C + top2.astype(np.int64)
    stds, ns = [], []
    for k in np.unique(key):
        m = key == k
        if m.sum() >= 20:
            stds.append(float(lw[m].std(0).mean()))
            ns.append(int(m.sum()))
    out["within_pair_logw_std_mean"] = float(np.average(stds, weights=ns)) if stds else None
    out["pairs_with_ge20_voxels"] = len(stds)
    if terms["gate"] is not None:
        g = terms["gate"]
        out.update(gate_mean=dict(zip(group_ids, g.mean(0).tolist())), gate_std=dict(zip(group_ids, g.std(0).tolist())),
                   gate_overall_mean=float(g.mean()), gate_frac_gt_0_9=float((g > 0.9).mean()),
                   gate_frac_lt_0_1=float((g < 0.1).mean()),
                   gate_hist=np.histogram(g.ravel(), bins=20, range=(0, 1))[0].tolist())
    return out


def run_state(ctx_by_split, ck_path, ds, device, group_ids):
    from src.stage08.evaluate import apply_op
    from src.ugl_net.evaluation import predict_switch_prob
    ck = torch_load(ck_path, "cpu")
    exp = ck["experiment"]
    model = build_refiner_from_ckpt(ck, device)
    C = len(class_names(ds))
    names = class_names(ds)
    res = {"experiment": exp, "seed": ck["seed"], "epoch": ck["epoch"], "family": "static" if exp in STATIC else "dynamic",
           "splits": {}}
    for sp, ctx in ctx_by_split.items():
        b, _, _ = op_params("P", ds)
        idx = np.flatnonzero(ctx.sel[b])
        terms = modulation_terms(model, ctx.data, idx)
        res["splits"][sp] = summarise(terms, ctx.top1[idx], ctx.top2[idx], group_ids, C)
        if exp not in ("E3_CPAR", "E5_Dynamic") and sp == "heldout":
            saved = model.pair_prior.clone()
            out = {}
            for tag in ("canonical", "prior_zeroed"):
                if tag == "prior_zeroed":
                    model.pair_prior.zero_()
                with torch.inference_mode():
                    prob, _ = predict_switch_prob(model, ctx.data, amp=True)
                final, _ = apply_op(ctx, prob.cpu().numpy(), "P", ds)
                met, _ = M.full_metrics(ctx.truth.W, final, names)
                out[tag] = {"mIoU": met["mIoU"], "OA": met["OA"], "switched_voxels": int((final != ctx.top1).sum())}
            model.pair_prior.copy_(saved)
            out["delta_mIoU_pp_zeroed_minus_canonical"] = 100 * (out["prior_zeroed"]["mIoU"] - out["canonical"]["mIoU"])
            out["delta_OA_pp_zeroed_minus_canonical"] = 100 * (out["prior_zeroed"]["OA"] - out["canonical"]["OA"])
            res["intervention_prior_zeroed_heldout"] = out
    del model
    return res
