import torch
from dataset.visdrone_dataset import VisDroneDataset
from utils.metrics import DetectionEvaluator, format_results

ds = VisDroneDataset("data/visdrone", "test", max_images=20)
targets = [ds[i][1] for i in range(len(ds))]
ones = lambda n: torch.ones(n)

cases = {
    "perfect": lambda t: {"boxes": t["boxes"], "labels": t["labels"], "scores": ones(len(t["labels"]))},
    "every box twice": lambda t: {"boxes": t["boxes"].repeat(2, 1), "labels": t["labels"].repeat(2),
                                  "scores": ones(2 * len(t["labels"]))},
    "every 2nd box dropped": lambda t: {"boxes": t["boxes"][::2], "labels": t["labels"][::2],
                                        "scores": ones(len(t["labels"][::2]))},
}
for name, fn in cases.items():
    ev = DetectionEvaluator(ds.class_names, with_pr=True)
    ev.update([fn(t) for t in targets], targets)
    pr = ev.compute()["pr"]
    print(f"{name:24s} precision {pr['precision']:.3f} | recall {pr['recall']:.3f}")