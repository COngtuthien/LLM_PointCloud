"""Model registry: name -> (constructor, input pipeline kind)."""
from __future__ import annotations

from src.models.dgcnn import DGCNNSemSeg
from src.models.kpconv import KPFCNN
from src.models.pointnet2_msg import PointNet2MSG
from src.models.randlanet import RandLANet

MODEL_KIND = {"PointNet2_MSG": "dense", "DGCNN": "dense", "KPConv": "kpconv", "RandLANet": "randla"}


def build_model(name: str, num_classes: int, mcfg: dict):
    a = mcfg.get("arch", {})
    if name == "PointNet2_MSG":
        return PointNet2MSG(num_classes, in_channel=3, radii_scale=a.get("radii_scale", 5.0),
                            npoints=tuple(a.get("npoints", (1024, 256, 64, 16))), dropout=a.get("dropout", 0.5))
    if name == "DGCNN":
        return DGCNNSemSeg(num_classes, in_channel=3, k=a.get("k", 20), emb_dims=a.get("emb_dims", 1024),
                           dropout=a.get("dropout", 0.5))
    if name == "KPConv":
        p = mcfg["pipeline"]
        return KPFCNN(num_classes, in_dim=4, first_dim=a.get("first_features_dim", 128),
                      dl0=p["first_subsampling_dl"], conv_radius=p["conv_radius"],
                      KP_extent=a.get("KP_extent", 1.2), num_layers=p["num_layers"])
    if name == "RandLANet":
        return RandLANet(num_classes, d_in=3, d_out=tuple(a.get("d_out", (16, 64, 128, 256, 512))),
                         dropout=a.get("dropout", 0.5))
    raise ValueError(name)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
