from pathlib import Path

from dataset.visdrone_dataset import VisDroneDataset
from utils.visualization import draw_boxes

ROOT = "data/visdrone"          # same path that worked before
OUT = Path("outputs/vis_check")
OUT.mkdir(parents=True, exist_ok=True)

# train=False -> original image; train=True -> may be flipped (tests hflip too)
plain = VisDroneDataset(ROOT, "train", train=False, max_images=20)
flip = VisDroneDataset(ROOT, "train", train=True, max_images=20)

for i in range(0, 20, 4):       # 5 images
    img, tgt = plain[i]
    draw_boxes(img, tgt["boxes"], tgt["labels"], None, plain.class_names).save(OUT / f"plain_{i}.jpg")

# the flip is random (50%), so save several tries of the same image
for k in range(4):
    img, tgt = flip[0]
    draw_boxes(img, tgt["boxes"], tgt["labels"], None, flip.class_names).save(OUT / f"flip_try{k}.jpg")

print("saved to", OUT.resolve())