"""Collect unannotated webcam frames locally, one keypress at a time."""
import argparse
from datetime import datetime
from pathlib import Path
from uuid import uuid4


def new_session(root=Path("datasets/raw")):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = root / f"{stamp}_{uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def save_frame(cv, frame, folder, number):
    ok, encoded = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    path = folder / f"{folder.name}_{number:04d}.jpg"
    with path.open("xb") as stream:
        try:
            stream.write(encoded.tobytes())
        except OSError:
            stream.close()
            path.unlink(missing_ok=True)
            raise
    return path


def capture(cv, camera, root=Path("datasets/raw")):
    cap = cv.VideoCapture(camera)
    title = "MedBox | Collect cartons"
    folder = None
    count = 0
    try:
        if not cap.isOpened():
            raise RuntimeError("Camera unavailable. Close other camera apps or try --camera 1.")
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("No camera frame received.")
            preview = frame.copy()
            cv.putText(preview, f"Space: save   Q: quit   Saved: {count}",
                       (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv.imshow(title, preview)
            key = cv.waitKey(20) & 255
            if key in (27, ord("q"), ord("Q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                if folder is None:
                    folder = new_session(root)
                path = save_frame(cv, frame, folder, count + 1)
                count += 1
                print(f"Saved {path}", flush=True)
    finally:
        cap.release()
        cv.destroyAllWindows()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("Camera index must be nonnegative.")
    import cv2
    print("Use only dummy cartons. Keep faces and personal details out of frame.")
    try:
        count = capture(cv2, args.camera)
    except (RuntimeError, OSError, cv2.error) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Session complete. Saved {count} images.")


if __name__ == "__main__":
    main()
