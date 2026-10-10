import torch
from torch.utils.data import DataLoader

from dataset.visdrone_dataset import VisDroneDataset, collate_fn
from models.msfad import build_model

cfg = {"min_size": 400, "max_size": 667, "num_classes": 11, "detections_per_img": 100,
       "msqm": {"num_queries": 1, "select_mode": "soft", "score": "variance"}}
ds = VisDroneDataset("data/visdrone", "train", max_images=4)
images, targets = next(iter(DataLoader(ds, batch_size=2, collate_fn=collate_fn)))
LR = 0.005

for name in ("baseline_randhead", "msqm"):
    torch.manual_seed(0)
    model = build_model(cfg, name).train()
    sum(model(list(images), list(targets)).values()).backward()

    g2, p2 = {}, {}
    for n, p in model.roi_heads.named_parameters():
        if p.grad is None:
            continue
        parts = n.split(".")
        key = ".".join(parts[:3]) if parts[1] == "msqm" else ".".join(parts[:2])
        g2[key] = g2.get(key, 0.0) + p.grad.pow(2).sum().item()
        p2[key] = p2.get(key, 0.0) + p.detach().pow(2).sum().item()

    print(f"--- {name}   (relative step size = lr * |grad| / |weights|)")
    for k in g2:
        print(f"  {k:32s} {LR * g2[k] ** 0.5 / p2[k] ** 0.5:.2e}")