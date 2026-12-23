"""Early stopping with minimum training length and a single conditional extension 100 -> 200 epochs.

Rules (Stage 05 protocol, monitor = validation mIoU, mode max):
  * best checkpoint   : every strictly higher validation mIoU is the new best (checkpoint selection), even if the
                        improvement is smaller than min_delta;
  * patience reference: an epoch counts as a MEANINGFUL improvement only if score >= patience_ref + min_delta
                        (min_delta = 0.001 absolute mIoU); then patience_ref = score and the counter resets;
  * early stop        : epoch >= min_epochs (50) and `patience` (20) consecutive epochs without meaningful improvement;
  * extension at 100  : if the run reaches epoch 100 without early stopping, extend to 200 only if
                          (a) the best epoch lies within the last `ext_window` (10) epochs, and
                          (b) best - max(score of epochs <= 100 - ext_window) >= ext_min_gain (0.001), and
                          (c) every recorded score / training loss so far is finite, and
                          (d) no sustained deterioration: mean(last 5 epochs) >= mean(epochs 91-95) - min_delta;
                        otherwise stop (COMPLETED_AT_100). Extension continues from the same optimizer/scheduler
                        state (no restart) and early stopping stays active; never beyond 200 epochs.
"""
from __future__ import annotations

import math

REASONS = ("EARLY_STOPPED", "COMPLETED_AT_100", "COMPLETED_AT_200", "NUMERICAL_FAILURE", "RESOURCE_BLOCKED",
           "INTERRUPTED_RESUMABLE", "FAILED")


class EarlyStopController:
    def __init__(self, min_epochs=50, initial_max_epochs=100, absolute_max_epochs=200, patience=20, min_delta=0.001,
                 early_stopping=True, extension=True, check_epoch=100, recent_window=10, minimum_recent_gain=0.001):
        self.cfg = dict(min_epochs=min_epochs, initial_max_epochs=initial_max_epochs,
                        absolute_max_epochs=absolute_max_epochs, patience=patience, min_delta=min_delta,
                        early_stopping=early_stopping, extension=extension, check_epoch=check_epoch,
                        recent_window=recent_window, minimum_recent_gain=minimum_recent_gain)
        self.s = {"epoch": 0, "scores": [], "best": -math.inf, "best_epoch": 0, "patience_ref": -math.inf,
                  "since_improve": 0, "max_epochs": initial_max_epochs, "extension_decided": False,
                  "extended": False, "extension_record": None, "finished": False, "stop_reason": None}

    @classmethod
    def from_config(cls, t: dict):
        es, ex = t.get("early_stopping", {}), t.get("extension", {})
        return cls(min_epochs=t["min_epochs"], initial_max_epochs=t["initial_max_epochs"],
                   absolute_max_epochs=t["absolute_max_epochs"], patience=es.get("patience", 20),
                   min_delta=es.get("min_delta", 0.001), early_stopping=es.get("enabled", True),
                   extension=ex.get("enabled", True), check_epoch=ex.get("check_epoch", 100),
                   recent_window=ex.get("recent_window", 10), minimum_recent_gain=ex.get("minimum_recent_gain", 0.001))

    def state_dict(self):
        return {"cfg": dict(self.cfg), "state": {k: (list(v) if isinstance(v, list) else v) for k, v in self.s.items()}}

    def load_state_dict(self, d):
        self.s = dict(d["state"])
        self.s["scores"] = list(self.s["scores"])

    @property
    def finished(self):
        return self.s["finished"]

    def _finish(self, reason):
        self.s["finished"] = True
        self.s["stop_reason"] = reason

    def update(self, epoch: int, score: float, numerically_ok: bool = True) -> dict:
        c, s = self.cfg, self.s
        if s["finished"]:
            raise RuntimeError("controller already finished")
        if epoch != s["epoch"] + 1:
            raise ValueError(f"expected epoch {s['epoch'] + 1}, got {epoch}")
        s["epoch"] = epoch
        s["scores"].append(float(score))
        ev = {"epoch": epoch, "is_best": False, "meaningful": False, "stop": False, "reason": None, "extension": None}
        if not numerically_ok or not math.isfinite(score):
            self._finish("NUMERICAL_FAILURE")
            ev.update(stop=True, reason="NUMERICAL_FAILURE")
            return ev
        if score > s["best"]:
            s["best"], s["best_epoch"] = float(score), epoch
            ev["is_best"] = True
        if score >= s["patience_ref"] + c["min_delta"]:
            s["patience_ref"] = float(score)
            s["since_improve"] = 0
            ev["meaningful"] = True
        else:
            s["since_improve"] += 1
        if c["early_stopping"] and epoch >= c["min_epochs"] and s["since_improve"] >= c["patience"]:
            self._finish("EARLY_STOPPED")
        elif epoch >= s["max_epochs"]:
            if (epoch == c["check_epoch"] and not s["extension_decided"]
                    and c["absolute_max_epochs"] > s["max_epochs"]):
                rec = self.extension_decision()
                s["extension_decided"] = True
                s["extension_record"] = rec
                ev["extension"] = rec
                if rec["extend"]:
                    s["extended"] = True
                    s["max_epochs"] = c["absolute_max_epochs"]
                else:
                    self._finish("COMPLETED_AT_100")
            else:
                self._finish("COMPLETED_AT_200" if epoch >= c["absolute_max_epochs"] else f"COMPLETED_AT_{epoch}")
        ev.update(stop=s["finished"], reason=s["stop_reason"])
        return ev

    def extension_decision(self) -> dict:
        c, s = self.cfg, self.s
        sc = s["scores"]
        e = s["epoch"]
        w = c["recent_window"]
        before = sc[:-w] if len(sc) > w else []
        best_before = max(before) if before else -math.inf
        recent_best = s["best_epoch"] > e - w
        gain = s["best"] - best_before
        finite = all(math.isfinite(x) for x in sc)
        last5 = sc[-5:]
        prev5 = sc[-10:-5]
        deteriorating = bool(prev5) and (sum(last5) / len(last5) < sum(prev5) / len(prev5) - c["min_delta"])
        extend = bool(c["extension"] and recent_best and gain >= c["minimum_recent_gain"] and finite
                      and not deteriorating)
        why = []
        if not c["extension"]:
            why.append("extension disabled")
        if not recent_best:
            why.append(f"best epoch {s['best_epoch']} not within the last {w} epochs")
        if not gain >= c["minimum_recent_gain"]:
            why.append(f"recent gain {gain:.5f} < {c['minimum_recent_gain']}")
        if not finite:
            why.append("non-finite validation score recorded")
        if deteriorating:
            why.append("sustained deterioration over the last 10 epochs")
        return {"epoch": e, "extend": extend, "best_epoch": s["best_epoch"], "best": s["best"],
                "best_before_window": None if not math.isfinite(best_before) else best_before,
                "recent_gain": None if not math.isfinite(gain) else gain, "deteriorating": deteriorating,
                "reason": "extended to absolute maximum: best within the recent window and gain >= threshold"
                if extend else "; ".join(why)}
