"""A CPU-first TorchVision object detector; no robot dependencies."""
from .detections import Detection, decode_predictions


class ObjectDetector:
    def __init__(self, threshold: float = 0.5, checkpoint=None):
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        self.torch = torch
        self.threshold = threshold
        if checkpoint is not None:
            from machine_learning.carton_model import restore
            from torchvision.transforms import ConvertImageDtype
            self.model = restore(checkpoint)
            self.transform = ConvertImageDtype(torch.float32)
            self.categories = ["background", "carton"]
            return
        self.weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.transform = self.weights.transforms()
        self.categories = self.weights.meta["categories"]
        self.model = ssdlite320_mobilenet_v3_large(weights=self.weights)
        self.model.to("cpu").eval()

    def detect(self, frame_bgr) -> list[Detection]:
        """Accept an OpenCV BGR image and return original-image pixel boxes."""
        import cv2

        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected a nonempty three-channel BGR image.")
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1)
        tensor = self.transform(tensor).to("cpu")
        with self.torch.inference_mode():
            prediction = self.model([tensor])[0]
        return decode_predictions(
            prediction["boxes"].cpu().tolist(),
            prediction["labels"].cpu().tolist(),
            prediction["scores"].cpu().tolist(),
            self.categories,
            width,
            height,
            self.threshold,
        )
