"""MedBox Letter v1. Coordinates are millimeters from the printed top left."""
import cv2
import numpy as np

SIZE = (279.4, 215.9)
ANCHORS = [(14, 14), (229.4, 14), (229.4, 165.9), (14, 165.9)]
CHECKS = [(140, 50), (140, 108), (140, 170)]
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def center(corners):
    # Intersect diagonals to account for perspective.
    a, b, c, d = np.column_stack((corners, np.ones(4)))
    p = np.cross(np.cross(a, c), np.cross(b, d))
    return p[:2] / p[2]


class Board:
    def __init__(self):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 2
        self.detector = cv2.aruco.ArucoDetector(DICT, params)
        self.reset()

    def reset(self):
        self.matrix = None
        self.check = ""
        self.errors = {}
        self.status = "Show all four corners"

    def click(self, x, y):
        if self.matrix is not None:
            self.check = "Last click " + self.reading((x, y))

    def reading(self, point):
        x, y = cv2.perspectiveTransform(np.float32([[point]]), self.matrix)[0, 0]
        if 0 <= x <= SIZE[0] and 0 <= y <= SIZE[1]:
            return f"({x:.1f}, {y:.1f}) mm"
        return "outside sheet"

    def update(self, frame):
        self.matrix = None
        self.errors = {}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for flipped in (False, True):
            corners, ids, _ = self.detector.detectMarkers(cv2.flip(gray, 1) if flipped else gray)
            markers = {}
            if ids is not None:
                for i, pts in zip(ids.ravel(), corners):
                    if i in markers:
                        markers[i] = None
                        continue
                    pts = pts.reshape(4, 2).copy()
                    if flipped:
                        pts[:, 0] = gray.shape[1] - 1 - pts[:, 0]
                    markers[i] = pts
            if all(markers.get(i) is not None for i in range(4)):
                break
        else:
            self.reset()
            return

        src = np.vstack([markers[i] for i in range(4)])
        dst = np.float32([(x+dx, y+dy) for x, y in ANCHORS
                          for dx, dy in [(0, 0), (36, 0), (36, 36), (0, 36)]])
        matrix, _ = cv2.findHomography(src, dst)
        self.status = "Poor fit - flatten sheet or move closer"
        if matrix is None:
            return
        residual = cv2.perspectiveTransform(src[None], matrix)[0] - dst
        if not np.max(np.linalg.norm(residual, axis=1)) <= 4:
            return
        self.matrix = matrix
        self.status = "Mapped"
        for i, expected in enumerate(CHECKS):
            pts = markers.get(i+4)
            if pts is not None:
                xy = cv2.perspectiveTransform(center(pts)[None, None], matrix)[0, 0]
                self.errors["ABC"[i]] = xy - expected

    def draw(self, frame, target):
        lines = [self.status]
        if self.matrix is not None:
            if target is not None:
                lines[0] += " | Center " + self.reading(target)
            for label in "ABC":
                error = self.errors.get(label)
                value = "hidden" if error is None else f"X {error[0]:+.1f}  Y {error[1]:+.1f} mm"
                lines.append(label + " error  " + value)
            lines.append(self.check)
        for i, line in enumerate(lines):
            for thickness, color in ((4, (0, 0, 0)), (1, (255, 255, 255))):
                cv2.putText(frame, line, (6, 46+20*i), cv2.FONT_HERSHEY_SIMPLEX,
                            min(0.55, frame.shape[1]/850), color, thickness)
