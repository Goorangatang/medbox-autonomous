"""Local single-class carton annotation. Run python -m machine_learning.label."""
import json
from pathlib import Path
from PIL import Image

SOURCE = Path("datasets/prepared/phone")
LABELS = Path("datasets/annotations")


def atomic_save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def rectangle(start, end, view, size):
    """Convert canvas drag endpoints to an original-image COCO rectangle."""
    left, top, w, h = view
    width, height = size
    def convert(x, y):
        return (round(max(0, min(w, x-left)) * width/w),
                round(max(0, min(h, y-top)) * height/h))
    a, b = convert(*start), convert(*end)
    x, y = min(a[0], b[0]), min(a[1], b[1])
    dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1])
    if dx >= 3 and dy >= 3:
        return [x, y, dx, dy]


class Dataset:
    def __init__(self, source=SOURCE, labels=LABELS):
        self.source, self.labels = source, labels
        self.state = labels / "progress.json"
        self.export = labels / "cartons.coco.json"
        self.rows = json.loads(self.state.read_text(encoding="utf-8")) if self.state.exists() else {}
        report = source / "report.jsonl"
        names = set()
        errors = 0
        if report.exists():
            for line in report.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                if entry["status"] in ("created", "existing"):
                    names.add(entry["jpeg"])
                elif entry["status"] == "error":
                    errors += 1
        if errors:
            raise ValueError(f"Check {errors} unreadable files in {report} and rerun preparation.")
        if not names:
            raise ValueError("Run python -m machine_learning.prepare_phone first.")
        self.names = sorted(names)
        for name in self.names:
            if Path(name).name != name or not (source / name).is_file():
                raise ValueError(f"Missing or invalid prepared image: {name}. Rerun preparation.")

    def pending(self):
        return [n for n in self.names if not self.rows.get(n, {}).get("reviewed")]

    def save(self, name, size, boxes, reviewed=False):
        self.rows[name] = dict(size=list(size), boxes=boxes, reviewed=reviewed)
        atomic_save(self.state, self.rows)
        if self.pending():
            self.export.unlink(missing_ok=True)
        else:
            self.write_coco()

    def write_coco(self):
        if self.pending():
            raise ValueError("Review every image before exporting.")
        images, annotations = [], []
        for i, name in enumerate(self.names, 1):
            row = self.rows[name]
            width, height = row["size"]
            images.append(dict(id=i, file_name=name, width=width, height=height))
            for box in row["boxes"]:
                x, y, w, h = box
                if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
                    raise ValueError(f"Invalid box in {name}")
                annotations.append(dict(id=len(annotations)+1, image_id=i, category_id=1,
                                        bbox=box, area=w*h, iscrowd=0))
        atomic_save(self.export, dict(images=images, annotations=annotations,
                                     categories=[dict(id=1, name="carton")]))


class Labeler:
    def __init__(self, root, data):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.data = root, data
        root.title("MedBox | Label cartons")
        root.geometry("960x700")
        root.minsize(710, 400)
        self.status = ttk.Label(root, padding=10, font=("Segoe UI", 12))
        self.status.pack(fill="x")
        self.canvas = tk.Canvas(root, bg="#152331", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.note = ttk.Label(root, padding=6)
        self.note.pack()
        bar = ttk.Frame(root, padding=6)
        bar.pack()
        for title, key, action in [
            ("Back", "Left", lambda: self.move(-1)), ("Undo last", "BackSpace", self.undo),
            ("No carton (N)", "n", lambda: self.confirm(True)),
            ("Skip", "Right", lambda: self.move(1)),
            ("Save & next (Enter)", "Return", lambda: self.confirm(False))]:
            ttk.Button(bar, text=title, command=action, takefocus=False).pack(side="left", padx=4)
            root.bind(f"<{key}>", lambda event, fn=action: fn())
        self.canvas.bind("<Configure>", self.render)
        self.canvas.bind("<ButtonPress-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        pending = data.pending()
        if pending:
            data.export.unlink(missing_ok=True)
        else:
            data.write_coco()
        self.index = data.names.index(pending[0]) if pending else 0
        self.load()

    def load(self):
        self.anchor = None
        self.name = self.data.names[self.index]
        with Image.open(self.data.source / self.name) as im:
            self.image = im.convert("RGB")
        row = self.data.rows.get(self.name, {})
        self.boxes = list(row.get("boxes", []))
        self.render()

    def render(self, event=None):
        from PIL import ImageTk
        self.anchor = None
        c = self.canvas
        cw, ch = c.winfo_width(), c.winfo_height()
        scale = min(cw/self.image.width, ch/self.image.height)
        w, h = max(1, round(self.image.width*scale)), max(1, round(self.image.height*scale))
        left, top = (cw-w)//2, (ch-h)//2
        self.view = left, top, w, h
        self.preview = ImageTk.PhotoImage(self.image.resize((w, h)))
        c.delete("all")
        c.create_image(left, top, anchor="nw", image=self.preview)
        sx, sy = w/self.image.width, h/self.image.height
        for x, y, bw, bh in self.boxes:
            c.create_rectangle(left+x*sx, top+y*sy, left+(x+bw)*sx, top+(y+bh)*sy,
                               outline="#37ff99", width=2)
        total = len(self.data.names)
        reviewed = total-len(self.data.pending())
        state = "Reviewed" if self.data.rows.get(self.name, {}).get("reviewed") else "Pending"
        self.status.config(text=f"Photo {self.index+1}/{total}    |    {len(self.boxes)} cartons    |    {state}    |    {reviewed}/{total} reviewed")
        self.note.config(text="Drag one tight rectangle per carton. Use No carton only for empty or unrelated scenes."
                         if reviewed < total else "All reviewed. Saved datasets/annotations/cartons.coco.json")

    def start(self, e):
        x, y, w, h = self.view
        if x <= e.x <= x+w and y <= e.y <= y+h:
            self.anchor = (e.x, e.y)

    def drag(self, e):
        if self.anchor:
            self.canvas.delete("drag")
            self.canvas.create_rectangle(*self.anchor, e.x, e.y, outline="yellow", width=2, tags="drag")

    def finish(self, e):
        if self.anchor:
            box = rectangle(self.anchor, (e.x, e.y), self.view, self.image.size)
            if box:
                self.boxes.append(box)
                self.store()
            self.render()

    def store(self, reviewed=False):
        self.data.save(self.name, self.image.size, list(self.boxes), reviewed)

    def undo(self):
        if self.boxes:
            self.boxes.pop()
            self.store()
            self.render()

    def move(self, step):
        self.index = (self.index + step) % len(self.data.names)
        self.load()

    def confirm(self, empty):
        if empty and self.boxes:
            self.note.config(text="Undo the boxes first if this scene really has no cartons.")
            return
        if not empty and not self.boxes:
            self.note.config(text="Draw a box or choose No carton. Skip leaves the image pending.")
            return
        self.store(True)
        self.render()
        pending = self.data.pending()
        if pending:
            self.index = next((i for i in range(self.index+1, len(self.data.names))
                               if self.data.names[i] in pending), self.data.names.index(pending[0]))
            self.load()
        else:
            from tkinter import messagebox
            messagebox.showinfo("MedBox", f"All {len(self.data.names)} images reviewed. Export saved to {self.data.export}")


def main():
    import tkinter as tk
    from tkinter import messagebox
    data = Dataset()
    root = tk.Tk()
    def failed(kind, error, trace):
        messagebox.showerror("MedBox | Check files before continuing", str(error))
        root.destroy()
    root.report_callback_exception = failed
    Labeler(root, data)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
