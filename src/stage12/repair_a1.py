"""One-off repair of the A1 / Paris-Lille-3D / seed 123 continuation (failed with exit 5 before its first new epoch).

The historical checkpoint has no `ctx_keep`, the constant list of kept context columns that the Stage 12 model stores as a
buffer. For A1 all columns are kept, so the buffer is 0..67. It is added to the Stage 12 COPIES of last.pth and best.pth.
Weights, optimizer, scheduler position, controller, RNG and the frozen code are not changed; Stage 11 files are only read."""
import torch

from src.stage12.common import CONFIGS, RES, head_dir12, load_json, now, save_json, sha256_file, stage11_head

DS, SEED = "ParisLille3D", 123


def main():
    d, src = head_dir12("A1", DS, SEED, False), stage11_head(DS, SEED, "NEUTRAL") / "checkpoints"
    ref = head_dir12("A3", DS, SEED, False) / "checkpoints/last.pth"
    keep = torch.load(ref, map_location="cpu", weights_only=False)["model"]["ctx_keep"]          # own checkpoint
    rec = {"created": now(), "reason": __doc__, "files": {}}
    if (d / "status.json").exists() and load_json(d / "status.json").get("epoch", 0) > 50:
        raise SystemExit("continuation already running or finished; nothing to repair")
    for f in ("last.pth", "best.pth"):
        p = d / "checkpoints" / f
        a = torch.load(p, map_location="cpu", weights_only=False)
        b = torch.load(src / f, map_location="cpu", weights_only=False)
        n = a["model"]["ctx_mean"].numel()
        assert torch.equal(keep, torch.arange(n)) and n == 68
        w = {k: v for k, v in a["model"].items() if k != "ctx_keep"}
        assert set(w) == set(b["model"]) and all(torch.equal(w[k], b["model"][k]) for k in w)
        h0 = sha256_file(p)
        a["model"]["ctx_keep"] = keep.clone()
        torch.save(a, p.with_suffix(".tmp"))
        p.with_suffix(".tmp").replace(p)
        rec["files"][f] = {"epoch": a["epoch"], "sha256_before": h0, "sha256_after": sha256_file(p), "source_sha256": sha256_file(src / f),
                           "weights_equal_to_source": True}
    # the repaired copy must load strictly and give the same outputs as the historical module
    from src.stage11.refiner import build_from_ckpt
    from src.stage12.model import build_from_ckpt12
    m0 = build_from_ckpt(torch.load(src / "best.pth", map_location="cpu", weights_only=False), "cpu")
    m1 = build_from_ckpt12(torch.load(d / "checkpoints/best.pth", map_location="cpu", weights_only=False), "cpu")
    rec["same_state"] = all(torch.equal(v, m1.state_dict()[k]) for k, v in m0.state_dict().items())
    assert rec["same_state"] and CONFIGS["A1"]["context"] == "full"
    save_json(RES / "audits/A1_EXTENSION_REPAIR.json", rec)
    print(rec["files"])


if __name__ == "__main__":
    main()
