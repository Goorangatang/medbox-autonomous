import unittest
import cv2
import numpy as np
from vision.board import Board, ANCHORS, CHECKS, DICT
from vision.__main__ import parse_args


def sheet():
    frame = np.full((1080, 1397, 3), 255, np.uint8)
    markers = [(x, y, 36) for x, y in ANCHORS]
    markers.extend((x-15, y-15, 30) for x, y in CHECKS)
    for i, (x, y, size) in enumerate(markers):
        x, y, n = round(x*5), round(y*5), size*5
        frame[y:y+n, x:x+n] = cv2.aruco.generateImageMarker(DICT, i, n)[:, :, None]
    return frame


class BoardTests(unittest.TestCase):
    def test_preview(self):
        args = parse_args("--camera 0 --preview-only --auto-paper".split())
        self.assertTrue(args.auto_paper)

    def test_mapping_and_loss(self):
        board = Board()
        frame = sheet()
        for image in (frame, cv2.flip(frame, 1)):
            board.update(image)
            self.assertEqual(set(board.errors), set("ABC"))
            for offset in board.errors.values():
                self.assertLess(np.linalg.norm(offset), 1)
        frame[:300, :300] = 255
        board.update(frame)
        self.assertIsNone(board.matrix)
        self.assertFalse(board.errors)

    def test_check_is_independent(self):
        frame = sheet()
        frame[775:1000, 600:800] = np.roll(frame[775:1000, 600:800], 25, axis=0)
        board = Board()
        board.update(frame)
        self.assertAlmostEqual(board.errors["C"][1], 5, delta=0.5)
