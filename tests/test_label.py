import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from PIL import Image
from machine_learning.label import Dataset, rectangle, Labeler


class Labels(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        names = ["a.jpg", "b.jpg"]
        for name in names:
            Image.new("RGB", (200, 100)).save(self.folder / name)
        (self.folder / "report.jsonl").write_text(
            "\n".join(json.dumps(dict(status="created", jpeg=n)) for n in names))
        self.data = Dataset(self.folder, self.folder / "labels")

    def test_coordinates(self):
        self.assertEqual(rectangle((110, 70), (0, 0), (10, 20, 100, 50), (200, 100)), [0, 0, 200, 100])
        self.assertIsNone(rectangle((10, 10), (10, 10), (0, 0, 100, 50), (200, 100)))

    def test_resume_and_export(self):
        d = self.data
        boxes = [[10, 10, 40, 20], [80, 30, 40, 50]]
        d.save("a.jpg", (200, 100), boxes)
        self.assertEqual(len(d.pending()), 2)
        d.save("a.jpg", (200, 100), boxes, True)
        d = Dataset(self.folder, d.labels)
        self.assertEqual(d.pending(), ["b.jpg"])
        self.assertFalse(d.export.exists())
        d.save("b.jpg", (200, 100), [], True)
        result = json.loads(d.export.read_text())
        self.assertEqual(len(result["images"]), 2)
        self.assertEqual([a["image_id"] for a in result["annotations"]], [1, 1])
        self.assertEqual(result["annotations"][1]["area"], 2000)
        d.save("a.jpg", (200, 100), [])
        self.assertFalse(d.export.exists())

    def test_gui(self):
        import tkinter as tk
        from unittest.mock import patch
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("No display")
        self.addCleanup(root.destroy)
        ui = Labeler(root, self.data)
        root.update()
        x, y, w, h = ui.view
        ui.canvas.event_generate("<ButtonPress-1>", x=x+10, y=y+10)
        ui.canvas.event_generate("<ButtonRelease-1>", x=x+100, y=y+100)
        self.assertEqual(len(ui.boxes), 1)
        ui.confirm(False)
        self.assertEqual(ui.name, "b.jpg")
        with patch("tkinter.messagebox.showinfo"):
            ui.confirm(True)
        self.assertTrue(self.data.export.exists())
