import torch
import torch.nn.functional as F
from torchvision.ops import box_convert


def regression_losses(predicted_boxes, target_boxes):
    """Equations 14 and 15 for corresponding positive RoIs."""
    if predicted_boxes.numel() == 0:
        zero = predicted_boxes.sum()
        return zero, zero

    predicted_size = predicted_boxes[:, 2:] - predicted_boxes[:, :2]
    target_size = target_boxes[:, 2:] - target_boxes[:, :2]
    intersection_size = (
        torch.minimum(predicted_boxes[:, 2:], target_boxes[:, 2:])
        - torch.maximum(predicted_boxes[:, :2], target_boxes[:, :2])
    ).clamp_min(0)
    intersection = intersection_size.prod(dim=1)
    union = predicted_size.prod(dim=1) + target_size.prod(dim=1) - intersection
    iou_loss = (1 - intersection / union.clamp_min(1e-7)).mean()

    smooth_l1 = F.smooth_l1_loss(
        box_convert(predicted_boxes, "xyxy", "cxcywh"),
        box_convert(target_boxes, "xyxy", "cxcywh"),
        beta=1.0,
        reduction="sum",
    )
    # Keep the coordinate sum per box and average over sampled positive boxes.
    return iou_loss, smooth_l1 / predicted_boxes.shape[0]
