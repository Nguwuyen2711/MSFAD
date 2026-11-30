import torch
from torchvision.models.detection.roi_heads import RoIHeads

from losses.total_loss import detection_losses


class MSFADRoIHeads(RoIHeads):
    """Reuse Faster R-CNN proposal sampling and detection postprocessing."""

    def forward(self, features, proposals, image_shapes, targets=None):
        if not self.training:
            return super().forward(features, proposals, image_shapes, targets)

        self.check_targets(targets)
        for target in targets:
            if target["labels"].dtype != torch.int64:
                raise TypeError("target labels must have dtype torch.int64")
            if not target["boxes"].is_floating_point():
                raise TypeError("target boxes must have a floating-point dtype")

        proposals, matched_idxs, labels, _ = self.select_training_samples(proposals, targets)
        pooled = self.box_roi_pool(features, proposals, image_shapes)
        logits, box_deltas = self.box_predictor(self.box_head(pooled))

        all_labels = torch.cat(labels)
        foreground = all_labels > 0
        deltas = box_deltas.unflatten(1, (-1, 4))[foreground, all_labels[foreground]]
        positive_proposals = torch.cat(proposals)[foreground].float()
        predicted_boxes = self.box_coder.decode_single(deltas.float(), positive_proposals)
        matched_boxes = torch.cat([
            target["boxes"][indices[image_labels > 0]]
            for target, indices, image_labels in zip(targets, matched_idxs, labels)
        ]).float()
        return [], detection_losses(logits, all_labels, predicted_boxes, matched_boxes)
