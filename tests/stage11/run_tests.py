"""Stage 11 numerical / unit tests (own runner; pytest is not installed on the server).

  python -m tests.stage11.run_tests            # all tests (GPU used when available)
  python -m tests.stage11.run_tests taps       # one group

taps        every backbone: the read-only feature hook leaves the logits bit-identical (same RNG state) and the
            classifier applied to the tapped feature reproduces the logits (point alignment), on a real
            validation coverage batch of the seed-42 checkpoint
adapter     AdaptedCPARRefiner: D = 128 -> initial state equal to the historical CPARRefiner of the same seed; D != 128
            -> common modules unchanged by the adapter, global RNG not consumed; forward shapes
corruption  operators reproducible per seed, label-free, realised fractions near the targets
voxelise    clean raw held-out scene re-voxelised with the frozen grid_subsample reproduces processed raw_to_sub /
            sub_xyz / sub_labels exactly (validates the 11D re-voxelisation path)
gate        S11CachedSplit-like gate selection = historical uncertainty_gate.select
"""
from __future__ import annotations

import sys
import traceback

import numpy as np
import torch

RESULTS = {}


def check(name, cond, detail=""):
    RESULTS[name] = (bool(cond), detail)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def test_taps():
    from src.stage11.backbones import FeatureTap, load_backbone, seed_all
    from src.stage11.common import ARCHS, MODERN
    from src.training.trainer import to_device
    from src.datasets.patch_dataset import CoveragePatches, SplitCloud
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cloud = SplitCloud("Toronto3D", "validation", max_points_per_scene=60000)
    for arch in ARCHS:
        ex, info = load_backbone(arch, "Toronto3D", 42, dev, runtime_name=f"test_tap_{arch}")
        cov = CoveragePatches(cloud, ex.mcfg["patch"]["M"], ex.mcfg["patch"]["N"], seed=0)
        items = [cov[i] for i in range(min(2, len(cov)))]
        batch = to_device(ex.collate(items), dev)
        with torch.no_grad():
            seed_all()
            ref = ex.forward(batch)
            tap = FeatureTap(ex.model, arch)
            seed_all()
            out = ex.forward(batch)
            f = tap.per_point(batch)
            rec = tap.classifier(ex.model)(f).float()
            tap.remove()
        check(f"taps.{arch}.logits_unchanged_by_hook", torch.equal(ref, out))
        check(f"taps.{arch}.feature_shape", f.shape == (out.shape[0], tap.dim), f"{tuple(f.shape)}")
        err = float((rec - out).abs().max())
        scale = float(out.abs().max())
        agree = float((rec.argmax(1) == out.argmax(1)).float().mean())
        check(f"taps.{arch}.classifier_reproduces_logits", err <= 0.05 * scale + 0.05 and agree > 0.99,
              f"max|d|={err:.4f} (scale {scale:.2f}), argmax agreement {agree:.4f}")
        h0 = info["state_sha256"]
        from src.stage11.common import state_hash
        check(f"taps.{arch}.weights_unchanged", state_hash(ex.model.state_dict()) == h0)
        del ex
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def test_adapter():
    from src.stage08.models import schema
    from src.stage11.refiner import build_adapted
    from src.ugl_net.common import load_cfg
    from src.ugl_net.cpar.model import build_cpar
    from src.ugl_net.trainer import seed_all
    ds = "Toronto3D"
    cfg = load_cfg("E4_LG_CPAR", ds, 42)
    sch = schema(ds)
    C = 8
    prior = np.zeros((C, C, sch["n_groups"]), np.float32)
    seed_all(42)
    ref = build_cpar(C, sch["n_columns"], cfg["model"] | {"cpar": cfg["cpar"]}, sch["column_group"], sch["n_groups"], prior, 42)
    r_after_ref = torch.rand(3)
    seed_all(42)
    a128 = build_adapted(C, sch["n_columns"], cfg["model"] | {"cpar": cfg["cpar"]}, sch["column_group"], sch["n_groups"], prior, 42, 128)
    r_after_128 = torch.rand(3)
    sd_r, sd_a = ref.state_dict(), a128.state_dict()
    check("adapter.D128_identical_initial_state", set(sd_r) == set(sd_a) and all(torch.equal(sd_r[k], sd_a[k]) for k in sd_r))
    check("adapter.D128_rng_stream_unchanged", torch.equal(r_after_ref, r_after_128))
    seed_all(42)
    a256 = build_adapted(C, sch["n_columns"], cfg["model"] | {"cpar": cfg["cpar"]}, sch["column_group"], sch["n_groups"], prior, 42, 256)
    r_after_256 = torch.rand(3)
    sd_b = a256.state_dict()
    common = [k for k in sd_r if not k.startswith("struct_")]
    check("adapter.D256_common_modules_equal_historical_init", all(torch.equal(sd_r[k], sd_b[k]) for k in common))
    check("adapter.D256_rng_stream_unchanged", torch.equal(r_after_ref, r_after_256))
    check("adapter.D256_params", a256.adapter_parameters() == 256 * 128 + 128, str(a256.adapter_parameters()))
    a256.eval()
    with torch.no_grad():
        z = a256(torch.randn(5, 256), torch.randn(5, sch["n_columns"]), torch.tensor([0, 1, 2, 3, 4]),
                 torch.tensor([1, 2, 3, 4, 5]))
    check("adapter.forward_shape", z.shape == (5,))
    sd = a256.state_dict()
    check("adapter.native_norm_buffers", sd["struct_mean"].shape == (256,) and sd["struct_std"].shape == (256,))
    # historical LG-CPAR seed-42 initial state equals the D=128 build (common trainable modules)
    from src.stage11.common import OUT_UGL
    ip = OUT_UGL / "E4_LG_CPAR" / ds / "seed42" / "checkpoints/initial.pth"
    if ip.exists():
        h = torch.load(ip, map_location="cpu", weights_only=False)["model"]
        keys = [k for k in h if not k.endswith(("_mean", "_std")) and k not in ("pair_prior",)]
        check("adapter.D128_equals_historical_LG_initial_trainables", all(torch.equal(h[k], sd_a[k]) for k in keys),
              f"{len(keys)} tensors")


def test_corruption():
    from src.stage11.corruption import corrupt
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 200, (400000, 3))
    xyz[:, 2] *= 0.1
    for kind, lv in [("noise", 0.03), ("dropout", 0.3), ("density", 0.5), ("density", 0.75), ("occlusion", 0.2)]:
        a = corrupt(xyz, kind, lv, 42)
        b = corrupt(xyz, kind, lv, 42)
        c = corrupt(xyz, kind, lv, 123)
        check(f"corruption.{kind}{lv}.reproducible", np.array_equal(a[1], b[1]) and np.array_equal(a[0], b[0]))
        check(f"corruption.{kind}{lv}.seed_dependent", not (np.array_equal(a[1], c[1]) and np.array_equal(a[0], c[0])))
        if kind != "noise":
            rf = a[2]["realised_removed_fraction"]
            tol = 0.02 if kind in ("dropout", "density") else 0.06
            check(f"corruption.{kind}{lv}.fraction", abs(rf - lv) <= tol or (kind == "occlusion" and lv <= rf <= lv + 0.08),
                  f"realised {rf:.3f}")
        else:
            check("corruption.noise.sigma", abs(a[2]["realised_sigma_m"] - lv) < 0.001, f"{a[2]['realised_sigma_m']:.4f}")
    a = corrupt(xyz, "density", 0.5, 42)
    check("corruption.density.non_uniform", a[2]["cell_removal_sd_pointweighted"] > 0.1,
          f"sd {a[2]['cell_removal_sd_pointweighted']:.3f}")


def test_voxelise():
    from src.datasets.dataset_info import PREPROCESS
    from src.datasets.preprocess import grid_subsample
    from src.stage11.common import PROJECT_ROOT, class_names
    from src.stage11.corruption import load_raw_scene
    ds, scene = "Toronto3D", "L002"
    xyz, lab = load_raw_scene(ds, scene)
    sub, sl, inv, _ = grid_subsample(xyz, lab, PREPROCESS["grid_size"], len(class_names(ds)))
    root = PROJECT_ROOT / "datasets/processed" / ds / scene
    check("voxelise.raw_to_sub_equal", np.array_equal(inv, np.load(root / "raw_to_sub.npy")))
    check("voxelise.sub_xyz_equal", np.array_equal(sub, np.load(root / "sub_xyz.npy")))
    check("voxelise.sub_labels_equal", np.array_equal(sl, np.load(root / "sub_labels.npy")))


def test_gate():
    from src.ugl_net.uncertainty_gate import scene_ranks, select
    from src.stage11.pipeline import Family
    rng = np.random.default_rng(1)
    arrs = {"a": {"margin": rng.random(1000).astype(np.float32)}, "b": {"margin": rng.random(500).astype(np.float32)}}
    sel, off = Family.gate(arrs, ["a", "b"], 0.05)
    m = np.concatenate([arrs["a"]["margin"], arrs["b"]["margin"]])
    ref = select(scene_ranks(m, off), off, 0.05)
    check("gate.equals_historical", np.array_equal(sel, ref) and sel.sum() == 50 + 25)


GROUPS = {"adapter": test_adapter, "corruption": test_corruption, "gate": test_gate, "voxelise": test_voxelise,
          "taps": test_taps}


def main():
    sel = sys.argv[1:] or list(GROUPS)
    for g in sel:
        try:
            GROUPS[g]()
        except Exception as e:
            traceback.print_exc()
            check(f"{g}.exception", False, f"{type(e).__name__}: {e}")
    n_fail = sum(not v[0] for v in RESULTS.values())
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    from src.stage11.common import R11, now, save_json
    save_json(R11 / "audits" / f"UNIT_TESTS_{'_'.join(sel)}.json",
              {"created": now(), "groups": sel, "passed": len(RESULTS) - n_fail, "failed": n_fail,
               "results": {k: {"pass": v[0], "detail": v[1]} for k, v in RESULTS.items()}})
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
