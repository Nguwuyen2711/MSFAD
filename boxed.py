import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from dataset.visdrone_dataset import VISDRONE_NAMES
from models.msfad import build_model
from utils.visualization import draw_boxes

WEIGHTS = r".krun\jobs\20261008-042144-bdb8d5\output\krun_outputs\outputs\best.pth"
#WEIGHTS = r".krun\jobs\20261003-030514-334f0d\output\krun_outputs\outputs\last.pth"
#WEIGHTS = r".krun\jobs\20261027-082406-348481\output\krun_outputs\outputs\best.pth"
#WEIGHTS = r"C:\MSFAD\ .krun\jobs\20261103-061555-93c66c\output\krun_outputs\outputs\best.pth"
# IMAGE = r"9999938_00000_d_0000058.jpg"
#IMAGE = r"C:\MSFAD\data\visdrone\images\train\9999938_00000_d_0000272.jpg"
#IMAGE = r"C:\MSFAD\data\visdrone\images\test\9999979_00000_d_0000022.jpg"
#IMAGE = r"C:\MSFAD\data\visdrone\images\train\0000120_03922_d_0000100.jpg"
IMAGE = r"trafficvn2.jpg"
CONF = 0.3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1) rebuild the architecture from the config stored in the checkpoint, then load the learned numbers
ckpt = torch.load(WEIGHTS, map_location=device, weights_only=False)
cfg = ckpt["cfg"]
# OLD
cfg["backbone"] = "resnet50"
cfg["c4"] = None
cfg["c5"] = None
cfg["blocks"] = [6, 3]

# NEW
# cfg["backbone"] = "resnet50"
# cfg["c4"] = 512
# cfg["c5"] = 1024
# cfg["blocks"] = [6, 3]

model = build_model(cfg, cfg.get("model", "baseline"), pretrained=False)
model.load_state_dict(ckpt["model"], strict=True)
model.to(device).eval()
class_names = ["__background__"] + [VISDRONE_NAMES[i] for i in cfg["keep_ids"]]

# 2) run one image
img = Image.open(IMAGE).convert("RGB")
with torch.no_grad():
    out = model([TF.to_tensor(img).to(device)])[0]

keep = out["scores"] >= CONF
boxes, labels, scores = out["boxes"][keep].cpu(), out["labels"][keep].cpu(), out["scores"][keep].cpu()

# 3) draw, save, show
annotated = draw_boxes(img, boxes, labels, scores, class_names)
annotated.save("result.jpg")
cv2.imshow("Detection result", cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR))
cv2.waitKey()
cv2.destroyAllWindows()

# 4) print each detection, like the YOLO loop
for box, lab, sc in zip(boxes.tolist(), labels.tolist(), scores.tolist()):
    print(f"Detected: {class_names[lab]} | Confidence: {sc:.2f} | Box: {[round(v, 1) for v in box]}")
print(f"{len(boxes)} objects with score >= {CONF}")