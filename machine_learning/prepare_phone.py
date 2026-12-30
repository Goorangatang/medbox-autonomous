"""Prepare local phone photos for annotation. Run from the project root."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

FORMATS = {".heif", ".heic", ".jpg", ".jpeg", ".png"}


def prepare(source, output):
    photos = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS)
    if not photos:
        raise ValueError(f"No supported photos found in {source.resolve()}")
    if any(p.suffix.lower() in {".heic", ".heif"} for p in photos):
        try:
            from pillow_heif import register_heif_opener
        except ImportError as exc:
            raise ValueError("Run python -m pip install -r requirements-phone.txt") from exc
        register_heif_opener()
    output.mkdir(exist_ok=True, parents=True)
    seen = {}
    counts = Counter()
    print(f"Found {len(photos)} photos.", flush=True)
    with (output / "report.jsonl").open("w", encoding="utf-8") as report:
        for index, photo in enumerate(photos, 1):
            row = {"source": photo.relative_to(source).as_posix()}
            try:
                digest = hashlib.sha256(photo.read_bytes()).hexdigest()
                dest = output / f"carton_{digest}.jpg"
                row["jpeg"] = dest.name
                if digest in seen:
                    row.update(status="duplicate", original=seen[digest])
                else:
                    if dest.exists():
                        with Image.open(dest) as saved:
                            saved.load()
                            if saved.format != "JPEG":
                                raise ValueError("Unexpected file at output path")
                        row["status"] = "existing"
                    else:
                        with Image.open(photo) as raw:
                            image = ImageOps.exif_transpose(raw).convert("RGB")
                        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                        image.info.clear()
                        with dest.open("xb") as stream:
                            try:
                                image.save(stream, format="JPEG", quality=95)
                                stream.flush()
                            except Exception:
                                stream.close()
                                dest.unlink(missing_ok=True)
                                raise
                        row["status"] = "created"
                    seen[digest] = row["source"]
            except Exception as exc:
                row.update(status="error", reason=str(exc))
                print(f"Check {photo.name}: {exc}")
            counts[row["status"]] += 1
            print(json.dumps(row), file=report, flush=True)
            if index % 10 == 0:
                print(f"{index}/{len(photos)}", flush=True)
    print(f"Ready: {len(seen)} (new: {counts['created']}, existing: {counts['existing']})"
          f" | Exact duplicates: {counts['duplicate']} | Errors: {counts['error']}")
    print(f"Output: {output.resolve()}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        result = prepare(Path("datasets/raw/phone"), Path("datasets/prepared/phone"))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    raise SystemExit(1 if result["error"] else 0)
