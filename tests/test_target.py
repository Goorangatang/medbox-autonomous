import unittest
from vision.detections import Detection
from vision.target import TargetPreview
from vision.__main__ import parse_args


def box(x=100):
    return Detection("carton", 0.7, (x, 100, x + 80, 160))


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.preview = TargetPreview()

    def step(self, *items):
        return self.preview.update(items, 640, 480)[1]

    def test_four_by_default(self):
        for _ in range(3):
            self.assertIsNone(self.step(box()))
        self.assertEqual(self.step(box()), (140, 130))

    def test_median_after_five(self):
        self.preview = TargetPreview(5)
        for x in [100, 102, 101, 99]:
            self.assertIsNone(self.step(box(x)))
        self.assertEqual(self.step(box(103)), (141, 130))

    def test_reset(self):
        for items in [(), (box(), box(250)), (box(0),), (box(300),)]:
            for _ in range(5):
                point = self.step(box())
            self.assertEqual(point, (140, 130))
            self.assertIsNone(self.step(*items))
            self.assertIsNone(self.step(box()))

    def test_slow_drift(self):
        for x in range(100, 200, 3):
            self.assertIsNone(self.step(box(x)))

    def test_opt_in(self):
        args = ["--camera", "0", "--model", "model.pth"]
        self.assertFalse(parse_args(args).target_preview)
        self.assertTrue(parse_args(args + ["--target-preview"]).target_preview)
