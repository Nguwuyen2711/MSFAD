import torch


def ignore_background(labels, candidates, ignored_boxes):
    """Exclude background candidates with at least half their area in an ignored box."""
    if ignored_boxes.numel() == 0:
        return
    for indices in torch.where(labels == 0)[0].split(8192):
        boxes = candidates[indices].float()
        size = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0)
        intersection = (
            torch.minimum(boxes[:, None, 2:], ignored_boxes[:, 2:])
            - torch.maximum(boxes[:, None, :2], ignored_boxes[:, :2])
        ).clamp_min(0).prod(dim=-1)
        covered = (intersection >= 0.5 * size.prod(dim=-1, keepdim=True)).any(dim=1)
        labels[indices[covered]] = -1
