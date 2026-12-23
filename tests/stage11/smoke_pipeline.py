"""Stage 11 pipeline smoke: head rebuild, 11D clean + one corruption, 11A head latency (short)."""
import time, numpy as np, torch
from src.stage11.backbones import torch_load
from src.stage11.refiner import build_from_ckpt
from src.stage11.pipeline import Family, MemCloud, METHODS
from src.stage11.corruption import corrupt, load_raw_scene
from src.datasets.preprocess import grid_subsample
from src.stage11.robustness import run_clean, cm_raw, summarise
from src.stage11.latency import head_latency
ck = torch_load("outputs/stage11/_smoke/cross_backbone/DGCNN/Toronto3D/seed42/LG/checkpoints/best.pth")
m = build_from_ckpt(ck, "cuda"); print("rebuild ok", m.adapter_parameters(), flush=True)
dev = torch.device("cuda")
t=time.time(); fam = Family("Toronto3D", dev); print("family", time.time()-t, flush=True)
t=time.time(); r = run_clean("Toronto3D", dev, fam); print("clean", round(time.time()-t), {k: round(r["methods"][k]["mIoU"],5) for k in METHODS}, r["timings"], flush=True)
xyz, lab = load_raw_scene("Toronto3D", "L002")
t=time.time(); xc, ret, info = corrupt(xyz, "occlusion", 0.2, 42); print("corrupt", round(time.time()-t,1), {k:v for k,v in info.items() if k!="centres_xy"}, flush=True)
sub, sl, inv, _ = grid_subsample(xc, lab[ret], 0.06, 8)
cloud = MemCloud("Toronto3D", "heldout", ["L002"], [sub], [sl])
t=time.time(); preds, T, _ = fam.run(cloud); print("run", round(time.time()-t), {k:v for k,v in T.items() if k!="backbone_info"}, flush=True)
clean = np.load("outputs/stage11/robustness/Toronto3D/clean_raw_predictions.npz")
for mth in METHODS:
    a = summarise(cm_raw(lab[ret], preds[mth][inv.astype(np.int64)], 8), list(range(8)))["mIoU"]
    b = summarise(cm_raw(lab[ret], clean[mth][ret], 8), list(range(8)))["mIoU"]
    print(mth, "clean-same-support", round(b,4), "corrupted", round(a,4), flush=True)
rows, meta = head_latency("Toronto3D", dev, warm=2, reps=5, log=print)
print("SMOKE_DONE", flush=True)
