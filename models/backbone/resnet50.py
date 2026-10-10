from torch import nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import TwoMLPHead
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def load_faster_rcnn(pretrained=True, min_size=800, max_size=1333):
    """torchvision Faster R-CNN (ResNet-50 + FPN), COCO-pretrained.
    Downloads about 160 MB of weights on first use (needs internet)."""
    weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    return fasterrcnn_resnet50_fpn(weights=weights, min_size=min_size, max_size=max_size)


class ResNet50FPN(nn.Module):
    """Photo lab + multi-lens camera: preprocess images, return multi-scale features."""

    def __init__(self, detector):
        super().__init__()
        self.transform = detector.transform   # resize, normalize, batch
        self.backbone = detector.backbone     # ResNet-50 + FPN

    def forward(self, images, targets=None):
        image_list, targets = self.transform(images, targets)
        features = self.backbone(image_list.tensors)
        # features keys: '0'=P2, '1'=P3, '2'=P4, '3'=P5, 'pool'=P6 (used only by the RPN)
        return image_list, targets, features

