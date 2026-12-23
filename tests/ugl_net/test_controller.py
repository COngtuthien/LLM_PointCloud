"""Early stopping / extension controller with synthetic validation histories."""
from __future__ import annotations

import math

from src.ugl_net.early_stopping import EarlyStopController


def _run(scores, **kw):
    c = EarlyStopController(**kw)
    ev = None
    for e, s in enumerate(scores, 1):
        ev = c.update(e, s)
        if ev["stop"]:
            break
    return c, ev


def test_min_epochs_enforced():
    # plateau from epoch 1: would stop at 21 without the minimum
    c, ev = _run([0.5] * 200)
    assert c.s["stop_reason"] == "EARLY_STOPPED" and c.s["epoch"] == 50


def test_early_stop_after_patience():
    up = [0.5 + 0.01 * i for i in range(60)]
    sc = up + [up[-1]] * 100  # last (meaningful) improvement at epoch 60
    c, _ = _run(sc)
    assert c.s["stop_reason"] == "EARLY_STOPPED" and c.s["epoch"] == 80
    assert c.s["best_epoch"] == 60


def test_small_improvements_update_best_but_not_patience():
    sc = [0.5 + 0.00001 * i for i in range(200)]  # strictly increasing, never by >= 0.001 within 100 epochs
    c, _ = _run(sc)
    # best checkpoint follows the actual maximum, patience counts only >= 0.001 gains
    assert c.s["best_epoch"] == c.s["epoch"] == 50
    assert c.s["stop_reason"] == "EARLY_STOPPED"


def test_completed_at_100_without_recent_gain():
    sc = [0.5 + 0.0012 * i for i in range(85)] + [0.5 + 0.0012 * 84] * 15  # best at 85
    c, ev = _run(sc)
    assert c.s["epoch"] == 100 and c.s["stop_reason"] == "COMPLETED_AT_100"
    assert c.s["extension_record"]["extend"] is False


def test_extension_and_maximum():
    sc = [0.3 + 0.0015 * i for i in range(300)]  # steadily improving
    c, _ = _run(sc)
    assert c.s["extended"] and c.s["extension_record"]["extend"]
    assert c.s["epoch"] == 200 and c.s["stop_reason"] == "COMPLETED_AT_200"


def test_extension_rejected_on_deterioration():
    sc = [0.3 + 0.0015 * i for i in range(95)] + [0.3 + 0.0015 * 95 + 0.002] + [0.40] * 4
    c, _ = _run(sc)
    assert c.s["epoch"] == 100 and not c.s["extended"]
    assert c.s["extension_record"]["deteriorating"]


def test_early_stop_still_active_after_extension():
    sc = [0.3 + 0.0015 * i for i in range(101)] + [0.3 + 0.0015 * 100] * 100
    c, _ = _run(sc)
    assert c.s["extended"] and c.s["stop_reason"] == "EARLY_STOPPED" and c.s["epoch"] == 121


def test_numerical_failure_and_state_roundtrip():
    c, ev = _run([0.5, 0.6, float("nan")])
    assert c.s["stop_reason"] == "NUMERICAL_FAILURE"
    c2 = EarlyStopController()
    for e, s in enumerate([0.5, 0.6, 0.61], 1):
        c2.update(e, s)
    d = c2.state_dict()
    c3 = EarlyStopController()
    c3.load_state_dict(d)
    e1 = c2.update(4, 0.7)
    e3 = c3.update(4, 0.7)
    assert e1 == e3 and c2.s == c3.s
    assert math.isclose(c3.s["best"], 0.7)
