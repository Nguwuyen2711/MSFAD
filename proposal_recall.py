import argparse

import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from dataset.visdrone_dataset import VisDroneDataset, collate_fn
from models.msfad import build_model

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--data-root", default="data/visdrone")
p.add_argument("--split", default="test")
p.add_argument("--max-images", type=int, default=None)
p.add_argument("--min-size", type=int, default=None)
p.add_argument("--max-size", type=int, default=None)
p.add_argument("--proposals", type=int, default=None)
a = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(a.weights, map_location=device, weights_only=False)
cfg = ckpt["cfg"]
model = build_model(cfg, cfg.get("model", "baseline"), pretrained=False)
model.load_state_dict(ckpt["model"])
model.to(device).eval()

if a.min_size:
    model.transform.min_size = (a.min_size,)
if a.max_size:
    model.transform.max_size = a.max_size
if a.proposals:
    model.rpn._pre_nms_top_n["testing"] = a.proposals
    model.rpn._post_nms_top_n["testing"] = a.proposals

ds = VisDroneDataset(a.data_root, a.split, cfg["keep_ids"], train=False, max_images=a.max_images)
loader = DataLoader(ds, batch_size=2, collate_fn=collate_fn)

best_iou, area = [], []
with torch.no_grad():
    for images, targets in loader:
        images = [im.to(device) for im in images]
        il, _ = model.transform(images)
        props, _ = model.rpn(il, model.backbone(il.tensors))      # proposals are in resized-image pixels
        for k, (pr, t) in enumerate(zip(props, targets)):
            h0, w0 = images[k].shape[-2:]
            h1, w1 = il.image_sizes[k]
            gb = t["boxes"].to(device) * torch.tensor([w1 / w0, h1 / h0, w1 / w0, h1 / h0], device=device)
            if len(gb) == 0:
                continue
            best_iou.append(box_iou(gb, pr).max(1).values.cpu())  # best proposal for each ground-truth box
            b = t["boxes"]
            area.append((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))

best, area = torch.cat(best_iou), torch.cat(area)
print(f"{len(best)} ground-truth objects, up to 1000 proposals per image")
side = area.sqrt()                    # geometric-mean side length in original pixels
print("by object side (px):")
for name, lo, hi in (("<8", 0, 8), ("8-16", 8, 16), ("16-24", 16, 24),
                     ("24-32", 24, 32), ("32-64", 32, 64), (">=64", 64, 1e9)):
    m = (side >= lo) & (side < hi)
    if m.any():
        print(f"  {name:6s} n={int(m.sum()):5d} | IoU>=0.5: {(best[m] >= 0.5).float().mean():.3f}"
              f" | IoU>=0.7: {(best[m] >= 0.7).float().mean():.3f}")