import torch
import math
from torch import nn
from torchvision.ops import roi_align
from torchvision.models.detection.rpn import RegionProposalNetwork

from models.ignore_regions import ignore_background


class IgnoreRegionRPN(RegionProposalNetwork):
    """Train objectness and box offsets using seen objects only."""

    def assign_targets_to_anchors(self, anchors, targets):
        seen_targets = [
            {"boxes": target["boxes"][target["labels"] > 0]} for target in targets
        ]
        labels, matches = super().assign_targets_to_anchors(anchors, seen_targets)
        for label, anchor, target in zip(labels, anchors, targets):
            ignore_background(label, anchor, target["boxes"][target["labels"] < 0])
        return labels, matches

    def compute_loss(self, objectness, pred_bbox_deltas, labels, regression_targets):
        if not torch.cat(labels).ge(0).any():
            return objectness.sum() * 0, pred_bbox_deltas.sum() * 0
        return super().compute_loss(objectness, pred_bbox_deltas, labels, regression_targets)

class RPNProposals(nn.Module):
    """The scout. Wraps torchvision's RPN.
    Proposals are in the coordinates of the RESIZED image, not the original one.
    In train mode, targets are required and rpn_losses is filled; in eval mode it is {}."""

    def __init__(self, detector):
        super().__init__()
        self.rpn = detector.rpn

    def forward(self, image_list, features, targets=None):
        proposals, rpn_losses = self.rpn(image_list, features, targets)
        return proposals, rpn_losses

class RoIPatchExtractor(nn.Module): #Region of Interest Align
    """Cut a 7x7 patch (49 tokens) per proposal from three FPN levels.
    Returns {'S': (R, 49, 256), 'M': (R, 49, 256), 'L': (R, 49, 256)}
    where R = total proposals in the batch, ordered image by image."""

    def __init__(self, levels=None, output_size=7, sampling_ratio=2):
        super().__init__()
        # scale name -> FPN key ('0'=P2, '1'=P3, '2'=P4, '3'=P5)
        self.levels = levels or {"S": "0", "M": "2", "L": "3"}
        self.output_size = output_size
        self.sampling_ratio = sampling_ratio

    def forward(self, features, proposals, image_shape):
        out = {}
        for scale, key in self.levels.items():
            fmap = features[key]
            stride = image_shape[0] / fmap.shape[-2]      # image px per feature cell
            patches = roi_align(
                fmap, proposals,
                output_size=(self.output_size, self.output_size),
                spatial_scale=1.0 / stride,
                sampling_ratio=self.sampling_ratio,
                aligned=True,
            )                                              # (R, C, 7, 7)
            out[scale] = patches.flatten(2).transpose(1, 2)  # (R, 49, C)
        return out
class ThreeScaleRoIPool(nn.Module):
    """Drop-in for torchvision's box_roi_pool: same call signature, but the same
    proposals are pooled from three FPN levels. Returns (R, 3, 256, 7, 7), order S, M, L."""

    def __init__(self, levels=("0", "2", "3"), output_size=7, sampling_ratio=2):
        super().__init__()
        self.levels = levels                  # '0' = P2, '2' = P4, '3' = P5
        self.output_size = output_size
        self.sampling_ratio = sampling_ratio

    def forward(self, features, proposals, image_shapes):
        max_h = max(s[0] for s in image_shapes)
        patches = []
        for key in self.levels:
            fmap = features[key]
            # same rule as torchvision's MultiScaleRoIAlign: the scale is a power of two
            scale = 2.0 ** round(math.log2(fmap.shape[-2] / max_h))
            patches.append(roi_align(
                fmap, proposals,
                output_size=(self.output_size, self.output_size),
                spatial_scale=scale, sampling_ratio=self.sampling_ratio, aligned=True,
            ))
        return torch.stack(patches, dim=1)    # (R, 3, C, 7, 7)
