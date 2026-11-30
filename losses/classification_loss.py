import torch.nn.functional as F


def classification_losses(logits, labels):
    """Equations 16 and 17 use the same one-hot target distribution."""
    if labels.numel() == 0:
        zero = logits.float().sum()
        return zero, zero

    # KL(target || prediction) equals cross entropy when target entropy is zero.
    cross_entropy = F.cross_entropy(logits.float(), labels)
    return cross_entropy, cross_entropy
