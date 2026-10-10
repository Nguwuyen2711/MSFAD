import os
import random

base = r"C:\MSFAD\data\visdrone"

images = sorted(os.listdir(os.path.join(base, 'images')))
annotations = sorted(os.listdir(os.path.join(base, 'annotations')))

print(f"Total images {len(images)}")
print(f"Total annotations {len(annotations)}")

img_stems = set(f.replace('.jpg','') for f in images)
ann_stems = set(f.replace('.txt','') for f in annotations)

matched   = img_stems & ann_stems
only_img  = img_stems - ann_stems
only_ann  = ann_stems - img_stems

print(f"\nMatched pairs:          {len(matched)}")
print(f"Images without labels:  {len(only_img)}")
print(f"Labels without images:  {len(only_ann)}")
file_stems = sorted(list(matched))

random.seed(42)
random.shuffle(file_stems)

#80/10/10 splits
n = len(file_stems)
n_train = int(n * 0.8)
n_val = int(n * 0.1)

train_stems = file_stems[:n_train]
val_stems = file_stems[n_train : n_train + n_val]
test_stems = file_stems[n_train + n_val:]

print(f"Train: {len(train_stems)}")
print(f"Val:   {len(val_stems)}")
print(f"Test:  {len(test_stems)}")
from pathlib import Path
import shutil

# Create directories
for split in ["train", "val", "test"]:
    Path(base, "images", split).mkdir(parents=True, exist_ok=True)
    Path(base, "annotations", split).mkdir(parents=True, exist_ok=True)


# Store the three splits
splits = {
    "train": train_stems,
    "val": val_stems,
    "test": test_stems
}


# Move files
for split, stems in splits.items():

    for stem in stems:

        image_src = Path(base, "images", f"{stem}.jpg")
        annotation_src = Path(base, "annotations", f"{stem}.txt")

        image_dst = Path(base, "images", split, f"{stem}.jpg")
        annotation_dst = Path(base, "annotations", split, f"{stem}.txt")

        shutil.move(str(image_src), str(image_dst))
        shutil.move(str(annotation_src), str(annotation_dst))

print("Dataset split completed!")