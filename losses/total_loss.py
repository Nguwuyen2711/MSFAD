from .classification_loss import classification_losses
from .regression_loss import regression_losses


def detection_losses(logits, labels, predicted_boxes, target_boxes):
    """Return the weighted terms of equation 18 for the training loop."""
    kl, cross_entropy = classification_losses(logits, labels)
    iou, smooth_l1 = regression_losses(predicted_boxes, target_boxes)
    return {
        "loss_fcas_kl": 0.5 * kl,
        "loss_fcas_ce": 0.5 * cross_entropy,
        "loss_box_iou": 0.7 * iou,
        "loss_box_smooth_l1": 0.7 * smooth_l1,
    }
