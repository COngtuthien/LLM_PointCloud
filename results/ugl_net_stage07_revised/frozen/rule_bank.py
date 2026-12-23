"""E4-Rule: deterministic rule-based class-pair prior from the archetype table configs/ugl_net/rule_prior.yaml.

Reads nothing but that table and the frozen feature-group ids (no GPT output, no teacher response, no measured data).
"""
from __future__ import annotations

import yaml

from src.ugl_net.common import CFG_DIR, class_names
from src.ugl_net.cpar.feature_groups import GROUP_IDS
from src.ugl_net.cpar.prior_bank import NEUTRAL_RATING, all_pairs, make_bank

RULE_CFG = CFG_DIR / "rule_prior.yaml"


def pair_ratings(a: dict, b: dict, group_property: dict) -> list[int]:
    out = []
    for g in GROUP_IDS:
        p = group_property[g]
        if p == "ZONE":
            out.append(3 if a["zone"] != b["zone"] else 1)
        elif p == "CONSTANT_2":
            out.append(2)
        else:
            out.append(1 + min(abs(int(a[p]) - int(b[p])), 3))
    return out


def build(ds: str, cfg: dict | None = None) -> dict:
    cfg = cfg or yaml.safe_load(open(RULE_CFG))
    cl = class_names(ds)
    table = cfg["classes"][ds]
    if sorted(table) != sorted(cl):
        raise ValueError(f"{ds}: rule table classes {sorted(table)} != taxonomy {sorted(cl)}")
    if sorted(cfg["group_property"]) != sorted(GROUP_IDS):
        raise ValueError("rule table group mapping does not cover the frozen feature groups exactly")
    excl = {tuple(sorted(x, key=cl.index)) for x in cfg.get("xyz_indistinguishable_pairs", {}).get(ds, [])}
    rat, why = {}, {}
    for p in all_pairs(cl):
        a, b = p.split("__")
        if (a, b) in excl:
            rat[p] = [NEUTRAL_RATING] * len(GROUP_IDS)
            why[p] = "xyz_indistinguishable exception (neutral)"
        else:
            rat[p] = pair_ratings(table[a], table[b], cfg["group_property"])
            why[p] = "archetype differences"
    return make_bank("rule", ds, cl, rat, meta={"rule_version": cfg["version"], "rule_reason": why,
                                                "source": "configs/ugl_net/rule_prior.yaml",
                                                "authorship": "deterministic rule-based control written by the AI "
                                                              "coding agent; no LLM pair-prior responses used"})
