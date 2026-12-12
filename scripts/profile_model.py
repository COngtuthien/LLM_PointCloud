"""Times data collation and forward/backward of one batch (debug utility)."""
import sys, time, functools
import torch
from src.training.trainer import load_config, to_device
from src.datasets.patch_dataset import SplitCloud, TrainPatches, COLLATE
from src.models import build_model, MODEL_KIND
ds, model = sys.argv[1], sys.argv[2]
ov = sys.argv[3:]
cfg = load_config(ds, model, ov); m = cfg["model_cfg"]
cloud = SplitCloud(ds, "train", max_points_per_scene=300000)
tp = TrainPatches(cloud, m["patch"]["M"], m["patch"]["N"], 100, cfg["augmentation"])
col = functools.partial(COLLATE[MODEL_KIND[model]], cfg=m.get("pipeline", {}))
t = time.time(); items = [tp[i] for i in range(m["batch_size"])]; t1 = time.time(); b = col(items); t2 = time.time()
print(f"patch extraction {t1-t:.2f}s, collate {t2-t1:.2f}s")
net = build_model(model, 9, m).cuda(); b = to_device(b, "cuda")
opt = torch.optim.SGD(net.parameters(), lr=1e-3)
for it in range(4):
    torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(b)
    torch.cuda.synchronize(); tf = time.time()
    out.float().sum().backward(); opt.step(); opt.zero_grad()
    torch.cuda.synchronize(); print(f"iter {it}: fwd {tf-t:.3f}s bwd {time.time()-tf:.3f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
if len(sys.argv) > 3 and "prof" in sys.argv[-1]: pass
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(b)
    out.float().sum().backward()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))
