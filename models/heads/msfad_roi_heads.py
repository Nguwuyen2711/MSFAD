import torch
from torchvision.models.detection.roi_heads import RoIHeads

from losses.total_loss import detection_losses
from models.ignore_regions import ignore_background


class MSFADRoIHeads(RoIHeads):
    """Reuse Faster R-CNN proposal sampling and detection postprocessing."""

    def sample_seen_proposals(self, proposals, targets):
        gt_boxes = [target["boxes"] for target in targets]
        gt_labels = [target["labels"] for target in targets]
        seen = [torch.where(labels > 0)[0] for labels in gt_labels]
        seen_boxes = [boxes[ids].to(p) for boxes, ids, p in zip(gt_boxes, seen, proposals)]
        seen_labels = [labels[ids] for labels, ids in zip(gt_labels, seen)]
        proposals = self.add_gt_proposals(proposals, seen_boxes)
        matches, labels = self.assign_targets_to_proposals(proposals, seen_boxes, seen_labels)
        for i, (boxes, categories, candidates) in enumerate(zip(gt_boxes, gt_labels, proposals)):
            ignore_background(labels[i], candidates, boxes[categories < 0])
            if seen[i].numel():
                matches[i] = seen[i][matches[i]]
        sampled = self.subsample(labels)
        return (
            [proposals[i][index] for i, index in enumerate(sampled)],
            [matches[i][index] for i, index in enumerate(sampled)],
            [labels[i][index] for i, index in enumerate(sampled)],
        )

    def postprocess_detections(self, class_logits, box_regression, proposals, image_shapes):
        if self.box_predictor.class_agnostic:
            box_regression = box_regression.repeat(1, class_logits.shape[1])
        return super().postprocess_detections(class_logits, box_regression, proposals, image_shapes)

    def forward(self, features, proposals, image_shapes, targets=None):
        if not self.training:
            return super().forward(features, proposals, image_shapes, targets)

        self.check_targets(targets)
        for target in targets:
            if target["labels"].dtype != torch.int64:
                raise TypeError("target labels must have dtype torch.int64")
            if not target["boxes"].is_floating_point():
                raise TypeError("target boxes must have a floating-point dtype")

        if self.box_predictor.class_agnostic:
            proposals, matched_idxs, labels = self.sample_seen_proposals(proposals, targets)
        else:
            proposals, matched_idxs, labels, _ = self.select_training_samples(proposals, targets)
        all_labels = torch.cat(labels)
        if all_labels.numel():
            pooled = self.box_roi_pool(features, proposals, image_shapes)
            box_features = self.box_head(pooled)
        else:
            box_features = proposals[0].new_empty((0, self.box_predictor.projection.in_features))
        logits, box_deltas = self.box_predictor(box_features)

        foreground = all_labels > 0
        if self.box_predictor.class_agnostic:
            deltas = box_deltas[foreground]
        else:
            deltas = box_deltas.unflatten(1, (-1, 4))[foreground, all_labels[foreground]]
        positive_proposals = torch.cat(proposals)[foreground].float()
        predicted_boxes = self.box_coder.decode_single(deltas.float(), positive_proposals)
        matched_boxes = torch.cat([
            target["boxes"][indices[image_labels > 0]]
            for target, indices, image_labels in zip(targets, matched_idxs, labels)
        ]).float()
        return [], detection_losses(logits, all_labels, predicted_boxes, matched_boxes)
