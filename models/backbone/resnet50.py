from torch import nn
from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.backbone_utils import BackboneWithFPN, resnet_fpn_backbone
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.resnet import ResNet, Bottleneck
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models.detection import FasterRCNN, fasterrcnn_resnet50_fpn


def load_faster_rcnn(pretrained=True, min_size=800, max_size=1333, c4=None, c5=None, blocks=(6, 3),
                     imagenet_only=False):
    """torchvision Faster R-CNN (ResNet-50 + FPN), COCO-pretrained.
    Downloads about 160 MB of weights on first use (needs internet)."""
    if c4 is None and c5 is None:
        if imagenet_only:
            weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = resnet_fpn_backbone(
                backbone_name="resnet50", weights=weights, trainable_layers=3 if pretrained else 5,
            )
            return FasterRCNN(backbone, num_classes=91, min_size=min_size, max_size=max_size)
        weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
        return fasterrcnn_resnet50_fpn(weights=weights, min_size=min_size, max_size=max_size)
    backbone = build_narrow_backbone(c4 or 1024, c5 or 2048, blocks, pretrained)
    return FasterRCNN(backbone, num_classes=91, min_size=min_size, max_size=max_size)

def build_narrow_backbone(c4=512, c5=1024, blocks=(6, 3), pretrained=True):
    body = ResNet(Bottleneck, [3, 4, blocks[0], blocks[1]], norm_layer=FrozenBatchNorm2d)
    body._norm_layer = lambda c: nn.GroupNorm(32, c) #trainable norm for the new, random stage
    body.inplanes = 512
    body.layer3 = body._make_layer(Bottleneck, c4 // 4, blocks[0], stride=2) #c4 
    body.layer4 = body._make_layer(Bottleneck, c5 // 4, blocks[1], stride=2) #c5
    if pretrained: #copy only tensors whose shapes still fit
        src = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).state_dict()
        mine = body.state_dict()
        ok = {k: v for k,v in src.items() 
              if k in mine and mine[k].shape == v.shape}
        print(f"loaded {len(ok)} of {len(mine)} tensors form ImageNet")
        body.load_state_dict(ok, strict=False)

    for n, p in body.named_parameters():
        if not n.startswith(("layer2", "layer3", "layer4")):
            p.requires_grad_(False)
    return BackboneWithFPN(body, {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}, [256, 512, c4, c5], 256, extra_blocks=LastLevelMaxPool())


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

