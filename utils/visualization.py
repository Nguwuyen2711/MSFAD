import torch
import torchvision.transforms.functional as TF
from PIL import ImageDraw

PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
]


def draw_boxes(image, boxes, labels, scores=None, class_names=None, width=2):
    """
    image:  PIL Image or (3, H, W) float tensor in 0-1
    boxes:  (N, 4) tensor of (x1, y1, x2, y2) pixels
    labels: (N,) int tensor (1..K)
    scores: optional (N,) tensor, shown next to the class name
    Returns a PIL Image with the boxes drawn on it.
    """
    if isinstance(image, torch.Tensor):
        image = TF.to_pil_image(image.detach().cpu())
    else:
        image = image.copy()
    draw = ImageDraw.Draw(image)

    for i, (box, lab) in enumerate(zip(boxes.tolist(), labels.tolist())):
        color = PALETTE[lab % len(PALETTE)]
        draw.rectangle(box, outline=color, width=width)
        text = class_names[lab] if class_names else str(lab)
        if scores is not None:
            text += f" {float(scores[i]):.2f}"
        draw.text((box[0], max(box[1] - 11, 0)), text, fill=color)
    return image