import unittest
from vision.detections import Detection, decode_predictions
from vision.__main__ import parse_args


class DetectionTests(unittest.TestCase):
    def test_center_and_json(self):
        item = Detection("bottle", 0.75, (10, 20, 30, 40))
        self.assertEqual(item.pixel_center, (20, 30))
        self.assertEqual(item.as_dict()["bbox_xyxy_pixels"], [10, 20, 30, 40])
        self.assertEqual(item.as_dict()["center_xy_pixels"], [20, 30])

    def test_threshold_clipping_and_sorting(self):
        result = decode_predictions(
            [[1, 2, 10, 20], [-5, 0, 120, 200], [2, 2, 8, 8]],
            [1, 2, 1], [.6, .9, .3], ["background", "cup", "bottle"], 100, 90,
        )
        self.assertEqual([d.label for d in result], ["bottle", "cup"])
        self.assertEqual(result[0].bbox_xyxy, (0, 0, 99, 89))

    def test_invalid_predictions_are_filtered(self):
        result = decode_predictions(
            [[5, 5, 4, 4], [0, 0, 4, 4], [0, 0, 4, 4],
             [0, 0, float("nan"), 4], [0, 0, 4, 4]],
            [1, 0, 9, 1, 1], [.8, .9, .9, .9, float("nan")],
            ["background", "bottle"], 10, 10,
        )
        self.assertEqual(result, [])

    def test_mismatched_arrays(self):
        with self.assertRaises(ValueError):
            decode_predictions([[0, 0, 1, 1]], [], [0.7], ["background"], 10, 10)

    def test_bad_threshold(self):
        with self.assertRaises(ValueError):
            decode_predictions([], [], [], [], 10, 10, 1.1)

    def test_camera_cli_without_model_dependencies(self):
        args = parse_args(["--camera", "0", "--preview-only"])
        self.assertEqual(args.camera, 0)
        self.assertTrue(args.preview_only)

    def test_image_cli_default_output(self):
        args = parse_args(["--image", "test.jpg"])
        self.assertEqual(args.output.as_posix(), "outputs/detection.jpg")


if __name__ == "__main__":
    unittest.main()
