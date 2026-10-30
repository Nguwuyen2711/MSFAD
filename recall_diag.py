import argparse

import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from dataset.visdrone_dataset import VisDroneDataset, collate_fn
from models.msfad import build_model


def gt_hits(pb, ps, gb, thr=0.5):
    """Greedy one-to-one matching, best score first. Returns which ground-truth boxes were found."""
    hit = torch.zeros(len(gb), dtype=torch.bool)
    if len(pb) == 0 or len(gb) == 0:
        return hit
    order = ps.argsort(descending=True)
    iou = box_iou(pb[order], gb)
    for i in range(len(order)):
        row = iou[i].clone()
        row[hit] = -1
        j = int(row.argmax())
        if row[j] >= thr:
            hit[j] = True
    return hit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data-root", default="data/visdrone")
    p.add_argument("--split", default="test")
    p.add_argument("--max-images", type=int, default=None)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.weights, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    model = build_model(cfg, cfg.get("model", "baseline"), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.roi_heads.detections_per_img = 500      # let it output more, we cap afterwards
    model.roi_heads.score_thresh = 0.001
    model.to(device).eval()

    ds = VisDroneDataset(a.data_root, a.split, cfg["keep_ids"], train=False, max_images=a.max_images)
    loader = DataLoader(ds, batch_size=2, collate_fn=collate_fn)
    preds, gts = [], []
    with torch.no_grad():
        for images, targets in loader:
            outs = model([im.to(device) for im in images])
            preds += [{k: o[k].cpu() for k in ("boxes", "scores", "labels")} for o in outs]
            gts += [{k: t[k] for k in ("boxes", "labels")} for t in targets]

    n_gt = sum(len(g["labels"]) for g in gts)
    print(f"{len(gts)} images, {n_gt} ground-truth objects, "
          f"max per image: {max(len(g['labels']) for g in gts)}")
    print(f"{'cap':>4} {'score>=':>8} | {'micro':>6} {'macro':>6} | {'small':>6} {'medium':>6} {'large':>6}")

    for cap, thr in [(100, 0.5), (100, 0.3), (100, 0.05), (500, 0.05), (500, 0.001)]:
        hits, areas, classes = [], [], []
        for p_, g_ in zip(preds, gts):
            k = p_["scores"].argsort(descending=True)[:cap]
            pb, ps, pl = p_["boxes"][k], p_["scores"][k], p_["labels"][k]
            m = ps >= thr
            pb, ps, pl = pb[m], ps[m], pl[m]
            hit = torch.zeros(len(g_["labels"]), dtype=torch.bool)
            for c in g_["labels"].unique().tolist():
                gi = (g_["labels"] == c).nonzero().squeeze(1)
                pm = pl == c
                hit[gi] = gt_hits(pb[pm], ps[pm], g_["boxes"][gi])
            gb = g_["boxes"]
            hits.append(hit)
            areas.append((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]))
            classes.append(g_["labels"])
        hit, area, cls = torch.cat(hits), torch.cat(areas), torch.cat(classes)
        micro = hit.float().mean().item()
        per_class = {int(c): hit[cls == c].float().mean().item() for c in cls.unique()}
        macro = sum(per_class.values()) / len(per_class)
        bucket = lambda lo, hi: hit[(area >= lo) & (area < hi)].float().mean().item()
        print(f"{cap:>4} {thr:>8} | {micro:>6.3f} {macro:>6.3f} | "
              f"{bucket(0, 32**2):>6.3f} {bucket(32**2, 96**2):>6.3f} {bucket(96**2, 1e12):>6.3f}")
        if (cap, thr) == (500, 0.05):
            print("   per-class recall:",
                  ", ".join(f"{ds.class_names[c]} {v:.2f}" for c, v in per_class.items()))

    small = sum(((g["boxes"][:, 2] - g["boxes"][:, 0]) * (g["boxes"][:, 3] - g["boxes"][:, 1]) < 32 ** 2).sum().item()
                for g in gts)
    print(f"objects under 32x32 px: {small} of {n_gt} ({100 * small / n_gt:.0f}%)")


if __name__ == "__main__":
    main()