import argparse
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from dataset.visdrone_dataset import VisDroneDataset, collate_fn
#from models.backbone.resnet50 import load_faster_rcnn
from utils.metrics import DetectionEvaluator, format_results
from models.msfad import build_model
from models.fcas.clip_encoder import encode_categories
warnings.filterwarnings("ignore", message="Encountered more than 100 detections")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/msfad.yaml")
    p.add_argument("--data-root", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--min-size", type=int, default=None)
    p.add_argument("--max-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-images", type=int, default=None, help="use only N images (smoke test)")
    p.add_argument("--count-only", action="store_true", help="print dataset sizes and exit")
    p.add_argument("--model", default="baseline", choices=["baseline", "baseline_randhead", "msqm", "msfad"])
    p.add_argument("--holdout-ids", type=int, nargs="+",
                   help="VisDrone category IDs excluded from MSFAD detector training")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num-queries", type=int, default=None)
    p.add_argument("--select-mode", choices=["soft", "hard"], default=None)
    p.add_argument("--score", choices=["variance", "learned"], default=None)
    p.add_argument("--optimizer", choices=["sgd", "adamw"], default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--tag", default="", help="free-text label, e.g. values_pos")
    p.add_argument("--no-ckpt", action="store_true", help="skip .pth files (diagnostic runs)")
    p.add_argument("--backbone", choices=["resnet18", "resnet50"], default=None)
    p.add_argument("--c4", type=int, default=None)
    p.add_argument("--c5", type=int, default=None)
    return p.parse_args()


# def build_baseline(cfg):
#     """COCO-pretrained Faster R-CNN with the last layer swapped for our classes."""
#     det = load_faster_rcnn(pretrained=True, min_size=cfg["min_size"], max_size=cfg["max_size"])
#     in_features = det.roi_heads.box_predictor.cls_score.in_features
#     det.roi_heads.box_predictor = FastRCNNPredictor(in_features, cfg["num_classes"])
#     det.roi_heads.detections_per_img = cfg["detections_per_img"]
#     return det
# """"build_baseline (transfer learning). Everything is pretrained on COCO, and only the final layer (FastRCNNPredictor: class scores plus box offsets) is new and random. This is called fine-tuning, and it's why 12 epochs can be enough."""
    

def train_one_epoch(model, loader, optimizer, scaler, device, use_amp):
    model.train()
    sums, count = {}, 0
    for i, (images, targets) in enumerate(loader):
        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        if not torch.isfinite(loss):
            print(f"  skipping batch {i}: non-finite loss {loss_dict}")
            continue

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()

        for k, v in loss_dict.items():
            sums[k] = sums.get(k, 0.0) + v.item()
        count += 1
        if i % 50 == 0:
            parts = " ".join(f"{k.replace('loss_', '')}={v.item():.3f}" for k, v in loss_dict.items())
            print(f"  iter {i}/{len(loader)} loss={loss.item():.3f} ({parts})")
    return {k: v / max(count, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate(model, loader, device, class_names):
    model.eval()
    ev = DetectionEvaluator(class_names)
    for images, targets in loader:
        outputs = model([im.to(device) for im in images])   # boxes are in original image pixels
        ev.update(outputs, targets)
    return ev.compute()


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg["backbone"] = (
        args.backbone
    or cfg.get("backbone", "resnet50")
    )   
    for cli, key in (("epochs", "epochs"), ("batch_size", "batch_size"), ("min_size", "min_size"),
                     ("max_size", "max_size"), ("workers", "num_workers"), ("out_dir", "out_dir"),
                     ("seed", "seed"), ("optimizer", "optimizer"), ("lr", "lr"), ("c4", "c4"), ("c5", "c5")):
        if getattr(args, cli) is not None:
            cfg[key] = getattr(args, cli)

    cfg["model"] = args.model          # stored in the checkpoint, so test.py can rebuild it
    holdout = sorted(set(args.holdout_ids or cfg.get("holdout_ids", [])))
    if holdout:
        if args.model != "msfad" or not set(holdout) < set(cfg["keep_ids"]):
            raise ValueError("holdout IDs must be a proper subset of keep_ids and require --model msfad")
        cfg["holdout_ids"] = holdout
        cfg["keep_ids"] = sorted(set(cfg["keep_ids"]) - set(holdout))
        cfg["num_classes"] = len(cfg["keep_ids"]) + 1
        print(f"Zero-shot split: seen IDs {cfg['keep_ids']}, held-out IDs {holdout}")
    cfg.setdefault("msqm", {})
    for flag in ("num_queries", "select_mode", "score"):
        if getattr(args, flag) is not None:
            cfg["msqm"][flag] = getattr(args, flag)
    
    on_kaggle = Path("/kaggle/input").exists()
    data_root = args.data_root or (cfg["data_root_kaggle"] if on_kaggle else cfg["data_root_local"])
    if not Path(data_root).exists():
        msg = f"data_root not found: {data_root}"
        if on_kaggle:
            seen = [str(p) for d in Path("/kaggle/input").iterdir() for p in [d, *d.iterdir()] if p.is_dir()]
            msg += "\n/kaggle/input contains:\n  " + "\n  ".join(seen)
        raise FileNotFoundError(msg)

    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = VisDroneDataset(data_root, "train", cfg["keep_ids"], train=True,
                               max_images=args.max_images, ignore_ids=holdout)
    val_ds = VisDroneDataset(data_root, "val", cfg["keep_ids"], train=False, max_images=args.max_images)
    if args.count_only:
        for name, ds in (("train", train_ds), ("val", val_ds)):
            print(f"{name}: {len(ds)} images")
        test_ds = VisDroneDataset(data_root, "test", cfg["keep_ids"], train= False)
        print(f"test: {len(test_ds)} images")
        return
    loader_kw = dict(batch_size=cfg["batch_size"], collate_fn=collate_fn,
                     num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    print(f"device={device} amp={use_amp} torch={torch.__version__}")
    print(f"data_root={data_root} | train={len(train_ds)} val={len(val_ds)} images | out={out_dir}")

    model = build_model(cfg, args.model)
    if args.model == "msfad":
        if len(train_ds.class_names) != cfg["num_classes"]:
            raise ValueError("num_classes must include background and match keep_ids")
        embeddings = encode_categories(train_ds.class_names)
        model.roi_heads.box_predictor.text_embeddings.copy_(embeddings)
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model={args.model} | trainable params={n_train:,}")

    params = [p for p in model.parameters() if p.requires_grad]
    if cfg["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg["momentum"],
                                    weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, history = -1.0, []
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        print(f"== epoch {epoch}/{cfg['epochs']} (lr={scheduler.get_last_lr()[0]:.5f})")
        #train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        parts = train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        train_loss = sum(parts.values())
        print("  loss parts:", {k.replace("loss_", ""): round(v, 3) for k, v in parts.items()})
        scheduler.step()
        res = evaluate(model, val_loader, device, train_ds.class_names)
        print(f"epoch {epoch}: train_loss={train_loss:.4f} | {time.time() - t0:.0f}s")
        print(format_results(res))

        ckpt = {"model": model.state_dict(), "epoch": epoch, "cfg": cfg, "val": res}
        torch.save(ckpt, out_dir / "last.pth")
        if res[cfg["select_metric"]] > best:
            best = res[cfg["select_metric"]]
            torch.save(ckpt, out_dir / "best.pth")
            print(f"  new best {cfg['select_metric']}={best:.4f} -> best.pth")

        history.append({"epoch": epoch, "train_loss": train_loss, "loss_parts": parts, **res})
        (out_dir / "log.json").write_text(json.dumps(history, indent=2))

def print_tree(root, max_depth=3, max_items=8):
    root = Path(root)

    def walk(p, depth):
        if depth > max_depth:
            return
        items = sorted(p.iterdir())
        for it in items[:max_items]:
            print("  " * depth + it.name + ("/" if it.is_dir() else ""))
            if it.is_dir():
                walk(it, depth + 1)
        if len(items) > max_items:
            print("  " * depth + f"... (+{len(items) - max_items} more)")

    print(root)
    walk(root, 1)

if __name__ == "__main__":
    main()
