"""Shared model construction for training and offline camera inference."""
from pathlib import Path
import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

FORMAT = "medbox-carton-frcnn320-v1"


def build(pretrained=True):
    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights, weights_backbone=None)
    model.backbone.requires_grad_(False)
    size = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(size, 2)
    return model


def restore(path):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT:
        raise ValueError("Expected a MedBox carton checkpoint.")
    model = build(pretrained=False)
    state = checkpoint["state"]
    # The pretrained backbone uses frozen batch normalization without counters.
    for name, value in model.state_dict().items():
        if name.endswith("num_batches_tracked"):
            state.setdefault(name, value)
    model.load_state_dict(state)
    return model.eval()
