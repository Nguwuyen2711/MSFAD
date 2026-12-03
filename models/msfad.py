from torch import nn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.faster_rcnn import TwoMLPHead
from models.backbone.resnet50 import (
    load_faster_rcnn as load_resnet50
)
from models.backbone.resnet18 import (
    load_faster_rcnn as load_resnet18
)
from models.msqm.msqm import MSQM, SCALES
from models.fcas.fcas import FCASPredictor
from models.heads.msfad_roi_heads import MSFADRoIHeads
from models.rpn.rpn import IgnoreRegionRPN, ThreeScaleRoIPool


class MSQMBoxHead(nn.Module):
    """Replaces torchvision's TwoMLPHead: (R, 3, 256, 7, 7) -> (R, 256)."""

    def __init__(self, msqm):
        super().__init__()
        self.msqm = msqm
        self.last_weights = None              # (R, 3): which scale was trusted, for analysis

    def forward(self, x):
        # (R, 3, C, 7, 7) -> three token sets (R, 49, C)
        tokens = {s: x[:, i].flatten(2).transpose(1, 2) for i, s in enumerate(SCALES)}
        a_opt, w = self.msqm(tokens)
        self.last_weights = w.detach()
        return a_opt


# def build_msfad(cfg, pretrained = True):
#     det = load_faster_rcnn(pretrained=pretrained, min_size=cfg["min_size"], max_size=cfg["max_size"])
#     det = load_detector(cfg, pretrained)
#     m = cfg.get("msqm", {})
#     c4=cfg.get("c4")
#     c5=cfg.get("c5")
#     msqm = MSQM(dim=256, num_heads=8, ffn_dim=1024,
#                 num_queries=m.get("num_queries", 1),
#                 select_mode=m.get("select_mode", "soft"),
#                 score=m.get("score", "variance"))
#     det.roi_heads.box_roi_pool = ThreeScaleRoIPool()
#     det.roi_heads.box_head = MSQMBoxHead(msqm)
#     det.roi_heads.box_predictor = FastRCNNPredictor(256, cfg["num_classes"])
#     det.roi_heads.detections_per_img = cfg["detections_per_img"]
#     return det

# def build_baseline(cfg, pretrained=True):
#     """COCO-pretrained Faster R-CNN with the last layer swapped for our classes."""
#     #det = load_faster_rcnn(pretrained=pretrained, min_size=cfg["min_size"], max_size=cfg["max_size"], c4=cfg.get("c4"), c5=cfg.get("c5"), blocks=cfg.get("blocks", (6, 3)))
#     det = load_faster_rcnn(
#     pretrained=pretrained,
#         min_size=cfg["min_size"],
#         max_size=cfg["max_size"],
#         backbone=cfg.get("backbone", "resnet50"),
#         c4=cfg.get("c4"),
#         c5=cfg.get("c5"),
#         blocks=cfg.get("blocks", (6, 3)),
#     )
#     det = load_detector(cfg, pretrained)
#     in_features = det.roi_heads.box_predictor.cls_score.in_features
#     det.roi_heads.box_predictor = FastRCNNPredictor(in_features, cfg["num_classes"])
#     det.roi_heads.detections_per_img = cfg["detections_per_img"]
    
#     return det
def build_msqm(cfg, pretrained=True):
    det = load_detector(cfg, pretrained)
    m = cfg.get("msqm", {})

    msqm = MSQM(
        dim=256,
        num_heads=8,
        ffn_dim=1024,
        num_queries=m.get("num_queries", 1),
        select_mode=m.get("select_mode", "soft"),
        score=m.get("score", "variance"),
    )

    det.roi_heads.box_roi_pool = ThreeScaleRoIPool()
    det.roi_heads.box_head = MSQMBoxHead(msqm)
    det.roi_heads.box_predictor = FastRCNNPredictor(
        256, cfg["num_classes"]
    )
    det.roi_heads.detections_per_img = cfg["detections_per_img"]
    return det


def build_msfad(cfg, pretrained=True):
    det = build_msqm(cfg, pretrained)
    zero_shot = bool(cfg.get("holdout_ids"))
    if zero_shot:
        rpn = det.rpn
        det.rpn = IgnoreRegionRPN(
            rpn.anchor_generator, rpn.head,
            rpn.proposal_matcher.high_threshold, rpn.proposal_matcher.low_threshold,
            rpn.fg_bg_sampler.batch_size_per_image, rpn.fg_bg_sampler.positive_fraction,
            rpn._pre_nms_top_n, rpn._post_nms_top_n, rpn.nms_thresh, rpn.score_thresh,
        )
    roi = det.roi_heads
    det.roi_heads = MSFADRoIHeads(
        roi.box_roi_pool,
        roi.box_head,
        FCASPredictor(256, cfg["num_classes"], class_agnostic=zero_shot),
        roi.proposal_matcher.high_threshold,
        roi.proposal_matcher.low_threshold,
        roi.fg_bg_sampler.batch_size_per_image,
        roi.fg_bg_sampler.positive_fraction,
        roi.box_coder.weights,
        roi.score_thresh,
        roi.nms_thresh,
        roi.detections_per_img,
    )
    return det


def build_baseline(cfg, pretrained=True):
    det = load_detector(cfg, pretrained)

    in_features = det.roi_heads.box_predictor.cls_score.in_features
    det.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, cfg["num_classes"]
    )
    det.roi_heads.detections_per_img = cfg["detections_per_img"]
    return det

def build_model(cfg, name="baseline", pretrained=True):
    if name == "msqm":
        return build_msqm(cfg, pretrained)
    if name == "msfad":
        return build_msfad(cfg, pretrained)
    det = build_baseline(cfg, pretrained)
    if name == "baseline_randhead":
        det.roi_heads.box_head = TwoMLPHead(256 * 7 * 7, 1024)   # fresh random fc6/fc7: the fair control
    elif name != "baseline":
        raise ValueError(f"unknown model: {name}")
    return det

def load_detector(cfg, pretrained=True):
    backbone_name = cfg.get("backbone", "resnet50")

    kwargs = {
        "pretrained": pretrained,
        "resnet50": load_resnet50,
        "resnet18": load_resnet18,
    }
    # if backbone_name not in loaders:
    #     raise ValueError(
    #         f"Unknown backbone: {backbone_name}"
    #     )

    # return loaders[backbone_name](
    #     pretrained=pretrained,
    #     min_size=cfg["min_size"],
    #     max_size=cfg["max_size"],
    # )

    if backbone_name == "resnet50":
        return load_resnet50(
            pretrained=pretrained,
            min_size=cfg["min_size"],
            max_size=cfg["max_size"],
            c4=cfg.get("c4"),
            c5=cfg.get("c5"),
            blocks=cfg.get("blocks", (6,3)),
            imagenet_only=bool(cfg.get("holdout_ids")),
        ) 
    if backbone_name == "resnet18":
        if cfg.get("c4") is not None or cfg.get("c5") is not None:
            raise ValueError("C4/C5 narrowing requires resnet50")
        return load_resnet18(pretrained=pretrained, min_size=cfg["min_size"], max_size=cfg["max_size"],)

    raise ValueError(f"Unknown backbone: {backbone_name}")

