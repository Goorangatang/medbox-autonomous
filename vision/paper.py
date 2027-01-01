"""Session-only perspective mapping for a flat practice sheet."""
import math


class Paper:
    order = ("top left", "top right", "bottom right", "bottom left")

    def __init__(self, width, height):
        self.size = width, height
        self.reset()

    def reset(self):
        self.points = []
        self.matrix = None
        self.check = ""

    def click(self, x, y):
        import cv2
        import numpy as np

        if self.matrix is not None:
            self.check = "Check: " + self.reading((x, y))
            return
        self.points.append((x, y))
        if len(self.points) < 4:
            return
        src = np.float32(self.points)
        if not cv2.isContourConvex(src) or cv2.contourArea(src, oriented=True) < 1000:
            self.reset()
            self.check = "Invalid corners. Retry."
            return
        w, h = self.size
        dst = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
        self.matrix = cv2.getPerspectiveTransform(src, dst)
        self.check = "Click a known point to check"

    def reading(self, point):
        import cv2
        import numpy as np

        if self.matrix is None or cv2.pointPolygonTest(np.float32(self.points), point, False) < 0:
            return "outside sheet"
        x, y, z = self.matrix @ (*point, 1)
        if not z or not all(math.isfinite(v) for v in (x, y, z)):
            return "invalid mapping"
        return f"({x/z:.1f}, {y/z:.1f}) mm"

    def draw(self, frame, target):
        import cv2

        for i, p in enumerate(self.points):
            cv2.circle(frame, p, 4, (0, 255, 255), -1)
            if i or self.matrix is not None:
                cv2.line(frame, self.points[i-1], p, (0, 255, 255), 1)
        if self.matrix is None:
            status = "Click " + self.order[len(self.points)]
        elif target is None:
            status = "Sheet mapped"
        else:
            status = "Projected center " + self.reading(target)
        for i, line in enumerate((status + " | R reset", self.check)):
            for thickness, color in ((4, (0, 0, 0)), (1, (255, 255, 255))):
                cv2.putText(frame, line, (5, 46 + i*22), cv2.FONT_HERSHEY_SIMPLEX,
                            min(0.55, frame.shape[1]/900), color, thickness)
