"""Estimate a steady box center for visual inspection only."""
from collections import deque
from math import dist
from statistics import median


class TargetPreview:
    def __init__(self, frames=4):
        self.frames = frames
        self.centers = deque(maxlen=self.frames)

    def update(self, detections, width, height):
        if len(detections) != 1 or detections[0].label != "carton":
            self.centers.clear()
            return ("Multiple detections" if len(detections) > 1 else "No carton"), None

        box = detections[0]
        left, top, right, bottom = box.bbox_xyxy
        if min(left, top, width - right, height - bottom) <= 2:
            self.centers.clear()
            return "Move away from edge", None

        center = box.pixel_center
        tolerance = min(0.015 * min(width, height), 0.15 * min(right-left, bottom-top))
        if any(dist(center, old) > tolerance for old in self.centers):
            self.centers.clear()
        self.centers.append(center)
        if len(self.centers) < self.frames:
            return f"Hold still {len(self.centers)}/{self.frames}", None
        x, y = (round(median(axis)) for axis in zip(*self.centers))
        return f"Stable center ({x}, {y}) px", (x, y)

    def draw(self, cv2, frame, detections):
        height, width = frame.shape[:2]
        message, point = self.update(detections, width, height)
        color = (255, 255, 0) if point else (0, 210, 255)
        if point:
            cv2.drawMarker(frame, point, color, cv2.MARKER_CROSS, 26, 2)
        text = "Preview | " + message
        scale = min(0.6, width / 720)
        cv2.putText(frame, text, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
        cv2.putText(frame, text, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)
        return point
