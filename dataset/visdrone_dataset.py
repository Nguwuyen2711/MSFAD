import random
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from utils.box_utils import xywh_to_xyxy, clip_boxes, valid_mask, hflip_boxes
#xywh_to_xyxy -> convert box format
#clip_boxes -> keep boxes inside image
#valid_mask -> remove invalid boxes
#adjust boxes after horizontal flip

# original VisDrone ids (0 = ignored region and 11 = others are never trained on)
VISDRONE_NAMES = {
    1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor",
}
IMG_EXTS = {".jpg", ".jpeg", ".png"}


class VisDroneDataset(Dataset):
    def __init__(self, root, split, keep_ids=None, train=False, max_images=None, ignore_ids=()):
        root = Path(root)
        self.img_dir = root / "images" / split
        self.ann_dir = root / "annotations" / split
        #example:MSFAD/images/val
        self.train = train
        self.ignore_ids = set(ignore_ids)

        keep_ids = sorted(keep_ids or VISDRONE_NAMES)
        # keep id of used object classes 
        # can understand as picked ids or pick ids form VISDRONE_NAMES
        # original id -> contiguous id starting at 1 (0 is background)
        self.id_map = {orig: i + 1 for i, orig in enumerate(keep_ids)}
        self.class_names = ["__background__"] + [VISDRONE_NAMES[i] for i in keep_ids]

        self.images = sorted(
            p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXTS
        )
        if max_images:
            self.images = self.images[:max_images]
            #can reduce 1000 img to first 100 img for useful testing long training run

            
    def __len__(self):
        return len(self.images)
        #how many samples are there in this dataset
        #5000 imgs -> return 5000
    def _read_annotations(self, ann_path):
        boxes = []
        labels = []
        #boxes: [[100, 50, 80, 150], [500, 200, 100, 60]]
        #labels: [1, 4]
        if ann_path.exists():
            #if the annotation file exists: read it
            #otherwise the function simpply returns empty tensors
            #some imgs may have no useable annotations so this might be useful
            for line in ann_path.read_text().strip().splitlines(): #read ann file - remove whitespace - split into lines - process each line
                parts = line.strip().split(",")
                #get something from 100, 200, 50, 20, 0 , 1 to
                #[
                # "100",
                # "200",
                # "50",
                # "20",
                # "0",
                # "1"
                #]


                if len(parts) < 6:#if any line less than 6 fields, ignore that line
                    continue #stop processing and move to the next line
                x, y, w, h = map(float, parts[:4]) #get the bounding box value
                cat = int(parts[5]) #get category; parts[5] is the category, example: car
                if cat not in self.id_map and cat not in self.ignore_ids:
                    continue
                boxes.append([x, y, w, h]) #store the box value
                labels.append(self.id_map.get(cat, -1))
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)# -1, 4 actually means (?, 4), if there are 12 numbers -> (3, 4)
        labels = torch.tensor(labels, dtype=torch.int64)
        return boxes, labels

    def __getitem__(self, idx): #give the sample number idx
        img_path = self.images[idx] #get img path
        img = Image.open(img_path).convert("RGB") #load img and make sure it has 3 channels
        W, H = img.size

        boxes, labels = self._read_annotations(self.ann_dir / f"{img_path.stem}.txt")#keep the name of the img before the 
                                                                                    #extension and change it to .txt extension so it would be more accurate
        boxes = clip_boxes(xywh_to_xyxy(boxes), W, H) #convert xywh to xyxy, clip the parts that go outside the img
        keep = valid_mask(boxes)
        boxes, labels = boxes[keep], labels[keep]

        img = TF.to_tensor(img)                 # (3, H, W), values 0-1, convert img to tensor
        if self.train and random.random() < 0.5: #work only during train
            img = img.flip(-1) #flip the img horizontally
            boxes = hflip_boxes(boxes, W) #also flip the bounding box

        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor(idx)} #put everything into the tensor
        return img, target


def collate_fn(batch):
    """Images have different box counts, so keep them as tuples, not one tensor."""
    return tuple(zip(*batch))
#each img has different objects detected -> different number of boxes, so this turn to
#a tuple of target dicts, not one stacked tensor

# images:
# (image1, image2, image3)

# targets:
# (target1, target2, target3)
