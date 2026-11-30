import argparse
import json
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset.visdrone_dataset import VisDroneDataset, collate_fn
from models.backbone.resnet50 import load_faster_rcnn
from utils.metrics import DetectionEvaluator, format_results

from models.msfad import build_model

warnings.filterwarnings("ignore", message="Encountered more than 100 detections")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data-root", default="data/visdrone")
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-images", type=int, default=None)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.weights, map_location=device, weights_only=False)  # your own file
    cfg = ckpt["cfg"]

    # print(
    #     "Checkpoint architecture:",
    #     cfg.get("backbone", "resnet50"),
    #     "C4:", cfg.get("c4"),
    #     "C5:", cfg.get("c5"),
    # )


    name = cfg.get("model", "baseline")
    if name != "msfad":
        # Keep the local override for the older ResNet-18 checkpoints.
        cfg["backbone"] = "resnet18"
        cfg["c4"] = None
        cfg["c5"] = None
        cfg["blocks"] = [6, 3]

    # rebuild the exact architecture used in training, then load the learned numbers
    det = build_model(cfg, name, pretrained=False)
    det.load_state_dict(ckpt["model"])
    det.to(device).eval()

    ds = VisDroneDataset(a.data_root, a.split, cfg["keep_ids"], train=False, max_images=a.max_images)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, collate_fn=collate_fn)

    ev = DetectionEvaluator(ds.class_names, with_pr=True)
    with torch.no_grad():
        for images, targets in loader:
            outputs = det([im.to(device) for im in images])
            ev.update(outputs, targets)
    res = ev.compute()

    print(f"split={a.split} | images={len(ds)} | weights={a.weights} (epoch {ckpt['epoch']})")
    print(format_results(res))
    out = Path(a.weights).with_name(f"{a.split}_results.json")
    out.write_text(json.dumps(res, indent=2))
    print("saved ->", out)


if __name__ == "__main__":
    main()
