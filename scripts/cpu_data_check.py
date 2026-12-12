"""CPU-only data-path preflight (no GPU): loading, label mapping, collate shapes, and the oracle
coverage/propagation/reprojection check for every model's input pipeline on one dataset."""
import json, sys, time
import numpy as np, torch
from src.datasets.dataset_info import IGNORE
from src.training.trainer import Experiment, load_config
from src.utils.common import PROJECT_ROOT, atomic_write_json, now
torch.set_num_threads(2)
ds = sys.argv[1]
out = {}
for m in ("RandLANet", "PointNet2_MSG", "DGCNN", "KPConv"):
    t = time.time()
    cfg = load_config(ds, m, ["smoke_max_points=200000", "model_cfg.num_workers=2", "model_cfg.batch_size=2"])
    exp = Experiment(ds, m, cfg, PROJECT_ROOT / f"tmp/cpucheck/{ds}/{m}", device="cpu", smoke=True, log_to_console=False)
    r = {}
    tr = exp.cloud("train")
    r["label_values_ok"] = all(set(np.unique(l).tolist()) <= set(range(exp.C)) | {IGNORE} for l in tr.labels)
    b = next(iter(exp.train_loader(1)))
    r["batch_points"] = int(sum(b["lengths"])); r["labels_shape_ok"] = int(b["labels"].numel()) == r["batch_points"]
    def oracle(bb):
        lab = bb["labels"].reshape(-1).clone(); lab[lab == IGNORE] = 0
        return torch.nn.functional.one_hot(lab, exp.C).float() * 10
    exp.forward = oracle
    for split in ("validation", "heldout"):
        lo, _ = exp.infer(split)
        ms, _ = exp.evaluate_sub(split, lo); mf, _ = exp.full_resolution_eval(split, lo)
        r[f"oracle_{split}_OA_sub"] = ms["OA"]; r[f"oracle_{split}_OA_full"] = mf["OA"]
    full = cfg["model_cfg"]["patch"]["N"] == cfg["model_cfg"]["patch"]["M"]
    r["passed"] = bool(r["label_values_ok"] and r["labels_shape_ok"] and r["oracle_validation_OA_sub"] > (0.999 if full else 0.8))
    r["seconds"] = round(time.time() - t, 1)
    out[m] = r; print(m, r, flush=True)
p = PROJECT_ROOT / "research_logs/smoke_tests.json"
d = json.load(open(p)); d.setdefault("cpu_data_path_checks", {})[ds] = {"time": now(), "results": out}
atomic_write_json(p, d)
