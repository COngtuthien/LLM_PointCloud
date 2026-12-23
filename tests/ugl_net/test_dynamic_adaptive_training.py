"""Stage 07B: adaptive training protocol, milestone checkpoints, matched configs, API / held-out safety."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import torch
import yaml

from src.ugl_net import trainer as tmod
from src.ugl_net.common import CFG_DIR, PROJECT_ROOT
from src.ugl_net.cpar import dynamic_trainer as dt
from src.ugl_net.early_stopping import EarlyStopController
from src.ugl_net.trainer import lr_at


def _y(n):
    return yaml.safe_load(open(CFG_DIR / f"{n}.yaml"))


def _ctl():
    return EarlyStopController.from_config(_y("common")["training"])


def test_variant_configs_differ_only_in_prior_bank_and_use_adaptive_protocol():
    a, b, c = _y("E5_Dynamic"), _y("E6_Dynamic_Rule"), _y("E6_Dynamic_LG")
    assert (a["dynamic"]["prior_bank"], b["dynamic"]["prior_bank"], c["dynamic"]["prior_bank"]) == ("neutral", "rule", "llm")
    for x in (a, b, c):
        x.pop("experiment")
        x["dynamic"].pop("prior_bank")
        assert "training" not in x, "no override: the historical adaptive protocol of common.yaml applies"
    assert a == b == c
    t = _y("common")["training"]
    assert (t["min_epochs"], t["initial_max_epochs"], t["absolute_max_epochs"]) == (50, 100, 200)
    assert t["early_stopping"]["patience"] == 20 and t["early_stopping"]["min_delta"] == 0.001
    assert t["scheduler"]["horizon_epochs"] == 200 and t["extension"]["check_epoch"] == 100
    assert a["train_pool"] == _y("E2")["train_pool"] and a["primary_eval"] == _y("E2")["primary_eval"]


def test_stop_at_50_when_plateaued():
    c = _ctl()
    for ep in range(1, 51):
        c.update(ep, 0.5 if ep == 1 else 0.5 + 1e-5 * ep)
    assert c.finished and c.s["stop_reason"] == "EARLY_STOPPED" and c.s["epoch"] == 50


def test_continue_past_50_and_extension_decision_at_100():
    c = _ctl()
    for ep in range(1, 101):
        c.update(ep, 0.5 + 0.0011 * (ep // 10))       # meaningful step every 10 epochs, best in 91-100
        if ep == 50:
            assert not c.finished
    assert c.s["extension_decided"] and c.s["extended"] and c.s["max_epochs"] == 200 and not c.finished


def test_no_extension_when_best_not_recent():
    c = _ctl()
    for ep in range(1, 101):
        c.update(ep, 0.5 + 0.0011 * min(ep // 9, 9))  # last meaningful gain at epoch 81
        if c.finished:
            break
    assert c.finished and c.s["stop_reason"] in ("COMPLETED_AT_100", "EARLY_STOPPED")


def test_absolute_maximum_200():
    c = _ctl()
    ep = 0
    while not c.finished:
        ep += 1
        c.update(ep, 0.5 + 0.0011 * (ep // 10))
    assert c.s["epoch"] == 200 and c.s["stop_reason"] == "COMPLETED_AT_200"


def test_lr_not_reset_across_milestones():
    sc = _y("common")["training"]["scheduler"]
    lrs = [lr_at(e, sc, 1e-3) for e in range(1, 201)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:])), "monotone cosine over the absolute 200-epoch horizon"
    assert abs(lr_at(101, sc, 1e-3) - lr_at(100, sc, 1e-3)) < 2e-5


class _Ctl:
    def __init__(self):
        self.s = {"epoch": 0}


def _fake_run(tmp):
    r = object.__new__(dt.DynamicRun)
    r.rd, r.ctrl = Path(tmp), _Ctl()
    r.milestones, r.final_milestones = dt.MILESTONES, dt.FINAL_MILESTONES
    (r.rd / "checkpoints").mkdir(parents=True, exist_ok=True)
    return r


def test_milestone_checkpoints_preserved():
    orig = tmod.Run.save_ckpt

    def fake_save(self, name, full=True):
        torch.save({"epoch": self.ctrl.s["epoch"]}, self.rd / "checkpoints" / name)
    tmod.Run.save_ckpt = fake_save
    try:
        with tempfile.TemporaryDirectory() as d:
            r = _fake_run(d)
            best_eps = {3, 40, 70, 120}
            for ep in range(1, 131):
                r.ctrl.s["epoch"] = ep
                if ep in best_eps:
                    r.save_ckpt("best.pth", full=False)
                r.save_ckpt("last.pth", full=True)
            ck = Path(d) / "checkpoints"
            ld = lambda n: torch.load(ck / n, weights_only=True)["epoch"]  # noqa: E731
            assert ld("best_upto_e050.pth") == 40 and ld("best_upto_e100.pth") == 70 and ld("best.pth") == 120
            assert ld("epoch050.pth") == 50 and ld("epoch100.pth") == 100 and not (ck / "epoch200.pth").exists()
    finally:
        tmod.Run.save_ckpt = orig


def test_no_api_no_key_no_heldout_in_stage07b_code():
    files = ["src/ugl_net/cpar/dynamic_modulation.py", "src/ugl_net/cpar/dynamic_model.py",
             "src/ugl_net/cpar/dynamic_trainer.py", "src/ugl_net/cpar/dynamic_verify.py"]
    for extra in ("src/ugl_net/cpar/dynamic_analysis.py", "src/ugl_net/cpar/dynamic_decision.py",
                  "src/ugl_net/cpar/dynamic_offline_check.py", "src/ugl_net/cpar/dynamic_report.py",
                  "src/ugl_net/cpar/dynamic_dryrun.py",
                  "src/ugl_net/stage07b.py"):
        if (PROJECT_ROOT / extra).exists():
            files.append(extra)
    for f in files:
        src = (PROJECT_ROOT / f).read_text(encoding="utf-8")
        imports = "\n".join(l for l in src.splitlines() if l.lstrip().startswith(("import ", "from ")))
        if f.endswith("stage07b.py"):   # the controller may READ the local ledger (pure accounting, no network)
            imports = imports.replace("from src.ugl_net.llm_teacher.budget import BudgetLedger", "")
        assert not re.search(r"openai|semantic_generation|llm_teacher", imports), f
        assert "OPENAI_API_KEY" not in src or f.endswith(("stage07b.py", "dynamic_offline_check.py")), f  # removal / absence check only
        assert not re.search(r"['\"](heldout|test)['\"]\s*[,)]", src), f
        assert "L002" not in src and "Lille2" not in src, f
