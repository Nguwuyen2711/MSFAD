import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou


class PRTracker:
    """Precision / recall at IoU 0.5, reported like Ultralytics: per class, at the score
    threshold that maximises the mean F1 over classes."""

    def __init__(self, class_names, iou_thr=0.5):
        self.names = class_names                     # index 0 = background
        self.iou_thr = iou_thr
        n = len(class_names)
        self.scores = [[] for _ in range(n)]
        self.tp = [[] for _ in range(n)]
        self.n_gt = [0] * n

    def update(self, preds, targets):
        for p, t in zip(preds, targets):
            pb, ps, pl = p["boxes"].cpu(), p["scores"].cpu(), p["labels"].cpu()
            tb, tl = t["boxes"].cpu(), t["labels"].cpu()
            for c in range(1, len(self.names)):
                gt = tb[tl == c]
                self.n_gt[c] += len(gt)
                m = pl == c
                if not m.any():
                    continue
                order = ps[m].argsort(descending=True)
                boxes, scores = pb[m][order], ps[m][order]
                hit = torch.zeros(len(boxes), dtype=torch.bool)
                if len(gt):
                    iou = box_iou(boxes, gt)                       # (n_pred, n_gt)
                    taken = torch.zeros(len(gt), dtype=torch.bool)
                    for i in range(len(boxes)):                    # best-scored boxes match first
                        cand = iou[i].clone()
                        cand[taken] = -1
                        j = int(cand.argmax())
                        if cand[j] >= self.iou_thr:
                            taken[j] = True
                            hit[i] = True
                self.scores[c].append(scores)
                self.tp[c].append(hit)

    def compute(self):
        ts = torch.linspace(0.01, 0.99, 99)
        classes = [c for c in range(1, len(self.names)) if self.n_gt[c] > 0]
        P = torch.zeros(len(classes), len(ts))
        R = torch.zeros_like(P)
        for k, c in enumerate(classes):
            if self.scores[c]:
                s, h = torch.cat(self.scores[c]), torch.cat(self.tp[c])
                sel = s[None, :] >= ts[:, None]                    # (thresholds, predictions)
                tp = (sel & h[None, :]).sum(1).float()
                P[k] = tp / sel.sum(1).float().clamp(min=1)
                R[k] = tp / self.n_gt[c]
        F1 = 2 * P * R / (P + R + 1e-9)
        best = int(F1.mean(0).argmax())
        return {
            "conf": float(ts[best]),
            "precision": float(P[:, best].mean()),
            "recall": float(R[:, best].mean()),
            "f1": float(F1[:, best].mean()),
            "per_class": {self.names[c]: [float(P[k, best]), float(R[k, best])]
                          for k, c in enumerate(classes)},
        }


class DetectionEvaluator:
    """Collects predictions batch by batch, then computes COCO-style mAP (and optionally P/R).
    Boxes must be in ORIGINAL image pixels."""

    def __init__(self, class_names, with_pr=False):
        self.class_names = class_names                # index 0 = background
        self.with_pr = with_pr
        self._build()

    def _build(self):
        self.metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
        self.pr = PRTracker(self.class_names) if self.with_pr else None

    def update(self, preds, targets):
        preds = [{k: p[k].detach().cpu() for k in ("boxes", "scores", "labels")} for p in preds]
        targets = [{k: t[k].detach().cpu() for k in ("boxes", "labels")} for t in targets]
        self.metric.update(preds, targets)
        if self.pr is not None:
            self.pr.update(preds, targets)

    def reset(self):
        self._build()

    def compute(self):
        r = self.metric.compute()
        out = {k: float(r[k]) for k in
               ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")}
        classes = r["classes"].reshape(-1).tolist()
        class_ap = r["map_per_class"].reshape(-1).tolist()
        out["per_class"] = {self.class_names[c]: v for c, v in zip(classes, class_ap)}
        if self.pr is not None:
            out["pr"] = self.pr.compute()
        return out


def format_results(res):
    lines = [
        f"mAP@0.5: {res['map_50']:.3f} | mAP: {res['map']:.3f} | mAP@0.75: {res['map_75']:.3f}",
        f"AP small: {res['map_small']:.3f} | medium: {res['map_medium']:.3f} | large: {res['map_large']:.3f}",
        "per-class AP: " + ", ".join(f"{k} {v:.3f}" for k, v in res["per_class"].items()),
    ]
    if "pr" in res:
        pr = res["pr"]
        lines.append(f"precision: {pr['precision']:.3f} | recall: {pr['recall']:.3f} | F1: {pr['f1']:.3f}"
                     f"  (IoU 0.5, at score >= {pr['conf']:.2f})")
        lines.append("per-class P/R: " + ", ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}"
                                                   for k, v in pr["per_class"].items()))
    return "\n".join(lines)
