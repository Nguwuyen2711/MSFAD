import torch
from torch.utils.data import DataLoader

from dataset.visdrone_dataset import VisDroneDataset, collate_fn
from models.msfad import build_model

cfg = {"min_size": 400, "max_size": 667, "num_classes": 11, "detections_per_img": 100,
       "msqm": {"num_queries": 1, "select_mode": "soft", "score": "variance"}}
ds = VisDroneDataset("data/visdrone", "train", max_images=2)
images, _ = next(iter(DataLoader(ds, batch_size=2, collate_fn=collate_fn)))

for name in ("baseline", "baseline_randhead", "msqm"):
    torch.manual_seed(0)
    model = build_model(cfg, name).eval()
    grab = {}
    model.roi_heads.box_head.register_forward_hook(lambda m, i, o: grab.update(out=o.detach()))
    with torch.no_grad():
        model(list(images))
    x = grab["out"]                                          # (R, features)
    share = ((x - x.mean(0)) ** 2).sum(1).mean() / (x ** 2).sum(1).mean()
    print(f"{name:18s} output {tuple(x.shape)} | share that differs between proposals: {share:.3f}")