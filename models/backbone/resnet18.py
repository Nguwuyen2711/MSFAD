
from torchvision.models import ResNet18_Weights
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone


def load_faster_rcnn(pretrained=True, min_size=800, max_size=1333):
    # ImageNet-pretrained ResNet-18. FPN and detection heads
    # are newly initialized.
    weights = ResNet18_Weights.DEFAULT if pretrained else None

    backbone = resnet_fpn_backbone(
        backbone_name="resnet18",
        weights=weights,
        trainable_layers=3,
    )

    # Outputs P2-P5 and a pooled level.
    # All FPN feature maps have 256 channels.
    detector = FasterRCNN(
        backbone=backbone,
        num_classes=91,
        min_size=min_size,
        max_size=max_size,
    )

    return detector
