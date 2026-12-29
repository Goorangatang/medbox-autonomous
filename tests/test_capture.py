import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from machine_learning.capture_dataset import capture, new_session, save_frame


class CaptureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cv = Mock()
        self.cv.getWindowProperty.return_value = 1
        self.cap = self.cv.VideoCapture.return_value
        self.frame = Mock()
        self.cap.read.return_value = (True, self.frame)
        self.cv.imencode.return_value = (True, memoryview(b"raw frame"))

    def test_manual_capture(self):
        self.cv.waitKey.side_effect = [-1, 32, 32, ord("q")]
        self.assertEqual(capture(self.cv, 0, self.root), 2)
        self.assertEqual(len(list(self.root.rglob("*.jpg"))), 2)
        self.assertIs(self.cv.imencode.call_args.args[1], self.frame)
        self.assertIsNot(self.cv.putText.call_args.args[0], self.frame)
        self.cap.release.assert_called_once()

    def test_no_automatic_saves(self):
        self.cv.waitKey.return_value = 27
        self.assertEqual(capture(self.cv, 0, self.root), 0)
        self.assertFalse(list(self.root.iterdir()))

    def test_separate_sessions_and_no_overwrite(self):
        folder = new_session(self.root)
        self.assertNotEqual(folder, new_session(self.root))
        save_frame(self.cv, self.frame, folder, 1)
        with self.assertRaises(FileExistsError):
            save_frame(self.cv, self.frame, folder, 1)

    def test_failed_read(self):
        self.cap.read.return_value = (False, None)
        with self.assertRaises(RuntimeError):
            capture(self.cv, 0, self.root)
        self.cap.release.assert_called_once()

    def test_real_jpeg(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV is required for JPEG round trip")
        image = np.full((80, 120, 3), 180, dtype=np.uint8)
        path = save_frame(cv2, image, new_session(self.root), 1)
        decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, image.shape)
        self.assertTrue(np.all(decoded == 180))
