import torch


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """(x, y, w, h) -> (x1, y1, x2, y2). boxes: (N, 4) float tensor."""
    x, y, w, h = boxes.unbind(-1)
    return torch.stack([x, y, x + w, y + h], dim=-1)


def clip_boxes(boxes: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Keep boxes inside the image."""
    boxes = boxes.clone()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
    return boxes


def valid_mask(boxes: torch.Tensor, min_size: float = 1.0) -> torch.Tensor:
    """True for boxes at least min_size wide and tall."""
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return (w >= min_size) & (h >= min_size)


def hflip_boxes(boxes: torch.Tensor, width: int) -> torch.Tensor:
    """Mirror boxes left-right: new x1 = W - old x2, new x2 = W - old x1."""
    boxes = boxes.clone()
    boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    return boxes