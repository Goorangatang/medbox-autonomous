import unittest
from importlib.util import find_spec
from vision.paper import Paper


@unittest.skipUnless(find_spec("cv2"), "OpenCV required for perspective tests")
class PaperTests(unittest.TestCase):
    def test_perspective_and_reset(self):
        paper = Paper(200, 100)
        for p in [(100, 0), (300, 0), (400, 300), (0, 300)]:
            paper.click(*p)
        # The diagonal intersection is the physical center.
        self.assertEqual(paper.reading((200, 100)), "(100.0, 50.0) mm")
        self.assertEqual(paper.reading((5, 10)), "outside sheet")
        paper.click(200, 100)
        self.assertIn("100.0", paper.check)
        paper.reset()
        self.assertIsNone(paper.matrix)
        self.assertFalse(paper.check)

    def test_crossed_corners(self):
        paper = Paper(200, 100)
        for p in [(0, 0), (200, 100), (200, 0), (0, 100)]:
            paper.click(*p)
        self.assertIsNone(paper.matrix)
        self.assertFalse(paper.points)
