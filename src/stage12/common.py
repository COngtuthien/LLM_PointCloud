"""Stage 12 constants, paths, experiment registry and head lookup.

Independent namespace (outputs/stage12, results/stage12, research_logs/stage12). Every Stage 00-11F artifact is a
read-only input. Protocol of every comparison: frozen PointNet++ MSG + multipass_r2 caches (the protocol all reused
heads were trained and selected on); backbone seed = head seed (three independently trained backbones) unless a table
says "fixed backbone" (historical seed-42 backbone, head seeds 42/123/2027; the only family in which E1 exists).

Notation verified from src/ugl_net/cpar/modulation.py (static LG-CPAR = E4_LG_CPAR):
    log w_g = alpha * (tanh(a_g) - mean_g tanh(a)) + gamma * P[c1, c2, g]      a = PairModulator(e1 | e2)
    x_mod[j] = x_norm[j] * exp(log w_group(j))      (6 confidence control columns keep weight 1)
alpha = learned_coef (0.35), gamma = prior_coef (0.30), beta = inference budget of the margin gate (0.05).
"""
from __future__ import annotations

from src.stage11.common import (DATASETS_, DS_LABEL, ENV_S09, KNOW, OUT11, OUT_UGL, PROJECT_ROOT, class_names,  # noqa
                                gpu_snapshot, historical_head_dir, jsonable, load_json, now, rel, save_json,
                                sha256_file, state_hash, timer)

STAGE = "stage12"
OUT = PROJECT_ROOT / "outputs/stage12"
RES = PROJECT_ROOT / "results/stage12"
LOG = PROJECT_ROOT / "research_logs/stage12"
TMUX = "lidar_Stage12"
ARCH = "PointNet2_MSG"
SEEDS = [42, 123, 2027]
SPLITS = ("validation", "heldout")
ALPHA, GAMMA, BETA, THRESHOLD = 0.35, 0.30, 0.05, 0.5
ALPHA_GRID = [0.0, 0.15, 0.35, 0.55, 0.75]
GAMMA_GRID = [0.0, 0.15, 0.30, 0.45, 0.60]
BETA_GRID = [0.0, 0.01, 0.03, 0.05, 0.10, 0.15, 0.20]
SHUFFLE_SEED = 20261213     # the permutation seed already predeclared in configs/ugl_net/stage07_revised.yaml
GEO_GROUPS = ["linearity", "planarity", "scattering", "orientation", "local_extent", "density",
              "local_vertical_offset", "column_height"]
SEM_GROUPS = ["semantic_context", "candidate_support"]
NEIGHBOUR_CONTROLS = ["s32_mean_entropy_norm", "s16_mean_margin"]     # neighbourhood predictions -> removed in A7


def _c(label, alpha=ALPHA, gamma=GAMMA, context="full", bank="llm", kind="train", phase=2, **kw):
    return dict(label=label, alpha=alpha, gamma=gamma, context=context, bank=bank, kind=kind, phase=phase, **kw)


CONFIGS = {
    "A0": _c("LG-CPAR Full", kind="reuse", phase=1),
    "A1": _c("w/o LLM Prior", gamma=0.0, bank="neutral", kind="reuse", phase=1),
    "A2": _c("w/o Adaptive Modulation", alpha=0.0),
    "A3": _c("w/o Re-weighting", alpha=0.0, gamma=0.0),
    "A4": _c("w/o Context Branch", alpha=0.0, gamma=0.0, context="none"),
    "A5": _c("w/o Selective Refinement", kind="inference", phase=1),
    "A6": _c("w/o Geometric Context", context="no_geometry", phase=3),
    "A7": _c("w/o Neighborhood Semantic Context", context="no_semantic", phase=3),
    "A8": _c("Shuffled Prior", bank="llm_shuffled", phase=3),
    "AL015": _c("alpha = 0.15", alpha=0.15, phase=3),
    "AL055": _c("alpha = 0.55", alpha=0.55, phase=3),
    "AL075": _c("alpha = 0.75", alpha=0.75, phase=3),
    "GA015": _c("gamma = 0.15", gamma=0.15, phase=3),
    "GA045": _c("gamma = 0.45", gamma=0.45, phase=3),
    "GA060": _c("gamma = 0.60", gamma=0.60, phase=3),
    "R0": _c("Reproduction of A0 (verification only)", kind="verify", phase=2),
}
ABLATIONS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
ALPHA_ID = {0.0: "A2", 0.15: "AL015", 0.35: "A0", 0.55: "AL055", 0.75: "AL075"}
GAMMA_ID = {0.0: "A1", 0.15: "GA015", 0.30: "A0", 0.45: "GA045", 0.60: "GA060"}
# the only reused head whose Stage 12 stopping rule was not yet met at epoch 50 (counter 17 < 20)
A1_EXTENSION = ("ParisLille3D", 123)
FIXED_FAMILY = {"E1": ("E1", None), "E2": ("E2", BETA), "E3_CPAR": ("E3_CPAR", BETA), "LG": ("E4_LG_CPAR", BETA)}


def head_dir12(cid, ds, seed, smoke=False):
    return OUT / ("_smoke/heads" if smoke else "heads") / ds / f"seed{seed}" / cid


def stage11_head(ds, seed, variant):
    exp = {"LG": "E4_LG_CPAR", "NEUTRAL": "E3_CPAR"}[variant]
    if seed == 42:
        return historical_head_dir(exp, ds, 42)
    return OUT11 / "cross_backbone" / ARCH / ds / f"seed{seed}" / variant


def needs_training(cid, ds, seed):
    k = CONFIGS[cid]["kind"]
    if cid == "A1":
        return (ds, seed) == A1_EXTENSION
    if cid == "A3":
        return seed != 42                 # A3 is functionally the historical E2; E2 exists for backbone seed 42
    if cid == "R0":
        return seed == 42
    return k == "train"


def head_path(cid, ds, seed):
    """(run directory, source) of the head used for configuration cid."""
    if cid in ("A0", "A5"):
        return stage11_head(ds, seed, "LG"), "historical" if seed == 42 else "stage11"
    if cid == "A1hist":
        return stage11_head(ds, seed, "NEUTRAL"), "historical" if seed == 42 else "stage11"
    if cid == "A1" and not needs_training(cid, ds, seed):
        return stage11_head(ds, seed, "NEUTRAL"), "historical" if seed == 42 else "stage11"
    if cid == "A3" and seed == 42:
        return historical_head_dir("E2", ds, 42), "historical"
    if "__h" in cid:                      # fixed-backbone family, e.g. E1__h123
        m, hs = cid.split("__h")
        return historical_head_dir(FIXED_FAMILY[m][0], ds, int(hs)), "historical"
    return head_dir12(cid, ds, seed), "stage12"


def load_head12(cid, ds, seed, device):
    from src.stage11.backbones import torch_load
    rd, src = head_path(cid, ds, seed)
    p = rd / "checkpoints/best.pth"
    ck = torch_load(p, "cpu")
    if src == "historical":
        from src.stage08.models import build_refiner_from_ckpt
        m = build_refiner_from_ckpt(ck, device)
    elif src == "stage11":
        from src.stage11.refiner import build_from_ckpt
        m = build_from_ckpt(ck, device)
    else:
        from src.stage12.model import build_from_ckpt12
        m = build_from_ckpt12(ck, device)
    info = {"config_id": cid, "source": src, "checkpoint": rel(p), "checkpoint_sha256": sha256_file(p),
            "experiment": ck["experiment"], "head_seed": int(ck["seed"]), "best_epoch": ck.get("epoch"),
            "backbone_sha256": ck["backbone"]["sha256"], "parameters": int(sum(q.numel() for q in m.parameters())),
            "state_sha256": state_hash(m.state_dict())}
    return m, info
