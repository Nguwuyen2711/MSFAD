import time

import cv2
import numpy as np
import torch

from dataset.visdrone_dataset import VISDRONE_NAMES
from models.msfad import build_model

# try:
#     import supervision as sv
#     HAVE_SV = True
# except ImportError:
#     HAVE_SV = False

WEIGHTS = r".krun\jobs\20261027-082406-348481\output\krun_outputs\outputs\best.pth"
#WEIGHTS = r"C:\MSFAD\.krun\jobs\20261103-061555-93c66c\output\krun_outputs\outputs\best.pth"
VIDEO = "people2.mp4"
CONF = 0.3          # YOLO's conf=0.55 is not comparable: these scores come from a different classifier
TRACK = True        # needs: pip install supervision (falls back to detection only)
MIN_SIZE = None     # e.g. 480 (with MAX_SIZE 800) trades accuracy for speed; None = the trained size
MAX_SIZE = None
SCALE = 0.8         # display size, like your original
SAVE_TO = None      # e.g. "out.mp4" writes the annotated video to a file

# BGR colours, one per class
PALETTE = [(75, 25, 230), (75, 180, 60), (25, 225, 255), (200, 130, 0), (48, 130, 245),
           (180, 30, 145), (240, 240, 70), (230, 50, 240), (60, 245, 210), (190, 190, 250)]

# ---- load our model (the architecture is rebuilt from the config stored in the checkpoint)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(WEIGHTS, map_location=device, weights_only=False)
cfg = ckpt["cfg"]
# cfg["backbone"] = "resnet50"
# cfg["c4"] = 512
# cfg["c5"] = 1024
# cfg["blocks"] = [6, 3]
model = build_model(cfg, cfg.get("model", "baseline"), pretrained=False)
model.load_state_dict(ckpt["model"])
model.to(device).eval()
if MIN_SIZE:
    model.transform.min_size = (MIN_SIZE,)
if MAX_SIZE:
    model.transform.max_size = MAX_SIZE
names = ["__background__"] + [VISDRONE_NAMES[i] for i in cfg["keep_ids"]]

# if TRACK and not HAVE_SV:
#     print("supervision is not installed -> running without tracking IDs")
#     TRACK = False
# tracker = sv.ByteTrack() if TRACK else None

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise SystemExit(f"cannot open {VIDEO}")
writer = None
previousTime = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # ---- replaces: results = model.track(frame, conf=0.55, ...)
    rgb = np.ascontiguousarray(frame[:, :, ::-1])                  # OpenCV is BGR, the model wants RGB
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
    with torch.no_grad():
        out = model([x])[0]
    keep = out["scores"] >= CONF
    boxes = out["boxes"][keep].cpu().numpy()
    scores = out["scores"][keep].cpu().numpy()
    labels = out["labels"][keep].cpu().numpy()

    ids = None
    # if tracker is not None:                                       # replaces: persist=True, tracker="bytetrack.yaml"
    #     det = sv.Detections(xyxy=boxes.astype(np.float32),
    #                         confidence=scores.astype(np.float32),
    #                         class_id=labels.astype(int))
    #     det = tracker.update_with_detections(det)
    #     boxes = det.xyxy
    #     scores = det.confidence if det.confidence is not None else np.zeros(len(det))
    #     labels = det.class_id if det.class_id is not None else np.zeros(len(det), dtype=int)
    #     ids = det.tracker_id

    # ---- replaces: annotated_frame = results[0].plot()
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i].astype(int)
        lab = int(labels[i])
        color = PALETTE[(lab - 1) % len(PALETTE)]
        text = f"{names[lab]} {scores[i]:.2f}"
        if ids is not None:
            text = f"#{int(ids[i])} " + text
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # ---- the rest is your original code
    frame = cv2.resize(frame, (int(frame.shape[1] * SCALE), int(frame.shape[0] * SCALE)))
    currentTime = time.time()
    fps = 1 / max(currentTime - previousTime, 1e-6)
    previousTime = currentTime
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if SAVE_TO and writer is None:
        writer = cv2.VideoWriter(SAVE_TO, cv2.VideoWriter_fourcc(*"mp4v"),
                                 cap.get(cv2.CAP_PROP_FPS) or 25, (frame.shape[1], frame.shape[0]))
    if writer is not None:
        writer.write(frame)

    cv2.imshow("Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()