import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
from machine_learning.label import Dataset
from machine_learning.train import read_data, split, train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        names = [f"{i}.jpg" for i in range(6)]
        for i, name in enumerate(names):
            image = Image.new("RGB", (160, 120), "white")
            if i < 3:
                ImageDraw.Draw(image).rectangle((10, 15, 60, 90), fill="blue")
            image.save(self.root / name)
        (self.root/"report.jsonl").write_text("".join(
            json.dumps(dict(jpeg=n, status="created"))+"\n" for n in names))
        self.data = Dataset(self.root, self.root/"annotations")
        for i, name in enumerate(names):
            self.data.save(name, (160, 120), [[10, 15, 50, 75]] if i < 3 else [], True)

    def test_split_and_pending(self):
        records = read_data(self.data)
        groups = split(records)
        self.assertEqual(groups, split(records))
        self.assertEqual(sorted(r for v in groups.values() for r in v), records)
        for v in groups.values():
            self.assertEqual(sum(bool(b) for _, b in v), 1)
        self.data.save("0.jpg", (160, 120), [])
        with self.assertRaisesRegex(ValueError, "pending"):
            read_data(self.data)

    def test_smoke(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Install torch for the training smoke test")
        import numpy as np
        from vision.detector import ObjectDetector
        torch.set_num_threads(2)
        out = self.root/"model"
        train(split(read_data(self.data)), self.root, out, 1, "cpu")
        self.assertTrue((out/"metrics.json").is_file())
        detector = ObjectDetector(checkpoint=out/"best.pth")
        self.assertIsInstance(detector.detect(np.zeros((120, 160, 3), dtype=np.uint8)), list)
