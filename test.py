import argparse
import json
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset.visdrone_dataset import VisDroneDataset, collate_fn
from models.fcas.clip_encoder import encode_categories
from utils.metrics import DetectionEvaluator, format_results

from models.msfad import build_model

warnings.filterwarnings("ignore", message="Encountered more than 100 detections")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data-root")
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--zero-shot", action="store_true",
                   help="evaluate seen and held-out prompts together and report both groups")
    p.add_argument("--prompt", action="append", default=[], metavar="ID=TEXT",
                   help="override a VisDrone text prompt during zero-shot evaluation")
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
    holdout = cfg.get("holdout_ids", [])
    if a.zero_shot and (name != "msfad" or not holdout):
        p.error("--zero-shot requires an MSFAD checkpoint trained with --holdout-ids")
    if a.prompt and not a.zero_shot:
        p.error("--prompt requires --zero-shot")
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

    eval_ids = sorted(cfg["keep_ids"] + holdout) if a.zero_shot else cfg["keep_ids"]
    root_key = "data_root_kaggle" if Path("/kaggle/input").exists() else "data_root_local"
    data_root = a.data_root or cfg.get(root_key, "data/visdrone")
    ds = VisDroneDataset(data_root, a.split, eval_ids, train=False, max_images=a.max_images)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, collate_fn=collate_fn)

    groups = {}
    if a.zero_shot:
        prompts = ds.class_names.copy()
        for entry in a.prompt:
            raw_id, _, prompt = entry.partition("=")
            if not raw_id.isdecimal() or int(raw_id) not in ds.id_map or not prompt.strip():
                p.error("--prompt must be a dataset category ID followed by = and nonempty text")
            prompts[ds.id_map[int(raw_id)]] = prompt.strip()
        det.roi_heads.box_predictor.set_text_embeddings(encode_categories(prompts))
        for group, ids in (("seen", cfg["keep_ids"]), ("unseen", holdout)):
            labels = torch.tensor([ds.id_map[i] for i in ids])
            groups[group] = labels, DetectionEvaluator(ds.class_names)

    ev = DetectionEvaluator(ds.class_names, with_pr=not a.zero_shot)
    with torch.no_grad():
        for images, targets in loader:
            outputs = det([im.to(device) for im in images])
            ev.update(outputs, targets)
            for labels, evaluator in groups.values():
                evaluator.update(filter_categories(outputs, labels), filter_categories(targets, labels))
    res = ev.compute()
    if groups:
        res["groups"] = {name: evaluator.compute() for name, (_, evaluator) in groups.items()}
        res["held_out_ids"] = holdout
        res["prompts"] = prompts

    print(f"split={a.split} | images={len(ds)} | weights={a.weights} (epoch {ckpt['epoch']})")
    print(format_results(res))
    for group, metrics in res.get("groups", {}).items():
        print(f"{group} classes\n{format_results(metrics)}")
    suffix = "zero_shot_results" if a.zero_shot else "results"
    out = Path(a.weights).with_name(f"{a.split}_{suffix}.json")
    out.write_text(json.dumps(res, indent=2))
    print("saved ->", out)


def filter_categories(detections, labels):
    filtered = []
    for detection in detections:
        keep = torch.isin(detection["labels"], labels.to(detection["labels"].device))
        filtered.append({key: detection[key][keep] for key in ("labels", "boxes", "scores")
                         if key in detection})
    return filtered


if __name__ == "__main__":
    main()
