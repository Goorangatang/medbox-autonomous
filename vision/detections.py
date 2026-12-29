"""Model-independent detection records and output validation."""
from dataclasses import dataclass
import math
from collections.abc import Sequence


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]

    @property
    def pixel_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 6),
            "bbox_xyxy_pixels": list(self.bbox_xyxy),
            "center_xy_pixels": list(self.pixel_center),
        }


def decode_predictions(
    boxes: Sequence[Sequence[float]],
    labels: Sequence[int],
    scores: Sequence[float],
    categories: Sequence[str],
    image_width: int,
    image_height: int,
    threshold: float = 0.5,
) -> list[Detection]:
    """Filter predictions and clip their coordinates to the original image."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if not len(boxes) == len(labels) == len(scores):
        raise ValueError("Prediction arrays must be the same length.")

    result = []
    for box, class_id, score in zip(boxes, labels, scores):
        if not math.isfinite(score) or not threshold <= score <= 1:
            continue
        if class_id <= 0 or class_id >= len(categories):
            continue
        label = categories[class_id]
        if not label or label == "N/A":
            continue
        if len(box) != 4 or not all(math.isfinite(v) for v in box):
            continue
        x1, y1, x2, y2 = (
            max(0, min(image_width - 1, round(box[0]))),
            max(0, min(image_height - 1, round(box[1]))),
            max(0, min(image_width - 1, round(box[2]))),
            max(0, min(image_height - 1, round(box[3]))),
        )
        if x2 <= x1 or y2 <= y1:
            continue
        result.append(Detection(label, float(score), (x1, y1, x2, y2)))
    return sorted(result, key=lambda d: d.confidence, reverse=True)
