import tempfile
import unittest
from pathlib import Path

from PIL import Image
from machine_learning.prepare_phone import prepare


class PhoneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "input"
        self.source.mkdir()
        self.output = Path(temp.name) / "output"

    def test_orientation_duplicate_corruption_and_rerun(self):
        photo = self.source / "first.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (2000, 1000)).save(photo, exif=exif)
        original = photo.read_bytes()
        (self.source / "second.jpg").write_bytes(original)
        (self.source / "bad.jpg").write_bytes(b"invalid")
        counts = prepare(self.source, self.output)
        self.assertEqual(counts, {"created": 1, "duplicate": 1, "error": 1})
        with Image.open(next(self.output.glob("*.jpg"))) as result:
            self.assertEqual(result.size, (800, 1600))
            self.assertFalse(result.getexif())
        self.assertEqual(prepare(self.source, self.output)["existing"], 1)
        self.assertEqual(photo.read_bytes(), original)

    def test_heic(self):
        try:
            from pillow_heif import register_heif_opener
        except ImportError:
            self.skipTest("Install requirements-phone.txt to test HEIC")
        register_heif_opener()
        Image.new("RGB", (128, 96), "green").save(self.source / "phone.HEIC", format="HEIF")
        self.assertEqual(prepare(self.source, self.output)["created"], 1)
        with Image.open(next(self.output.glob("*.jpg"))) as result:
            self.assertEqual(result.format, "JPEG")
            self.assertEqual(result.size, (128, 96))
