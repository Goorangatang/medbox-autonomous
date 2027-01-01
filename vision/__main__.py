"""Run MedBox's first image or webcam object-detection demo."""
import argparse
import json
import math
from pathlib import Path
import sys


def confidence(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Confidence must be numeric.") from error
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("Confidence must be between 0 and 1.")
    return number


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int, help="Webcam index (usually 0).")
    source.add_argument("--image", type=Path, help="Path to an input photo.")
    cli.add_argument("--preview-only", action="store_true", help="Preview the webcam without loading ML.")
    cli.add_argument("--confidence", type=confidence, default=0.5)
    cli.add_argument("--output", type=Path, default=None, help="Save annotated image (image mode only).")
    cli.add_argument("--json", type=Path, default=None, help="Save detection JSON (image mode only).")
    cli.add_argument("--show", action="store_true", help="Show annotated image in a window.")
    cli.add_argument("--model", type=Path, help="Local MedBox carton checkpoint")
    cli.add_argument("--target-preview", action="store_true",
                     help="Mark one steady carton center in webcam pixels only.")
    cli.add_argument("--stable-frames", type=int, default=4, help="Frames for a steady target.")
    sheet = cli.add_mutually_exclusive_group()
    sheet.add_argument("--auto-paper", action="store_true", help="Track the MedBox Letter v1 sheet.")
    sheet.add_argument("--paper-mm", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"),
                     help="Map four clicked sheet corners in camera mode.")
    return cli


def parse_args(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.camera is not None and args.camera < 0:
        cli.error("Camera index cannot be negative.")
    if args.preview_only and args.camera is None:
        cli.error("--preview-only requires --camera.")
    if args.camera is not None and (args.output or args.json or args.show):
        cli.error("--output, --json and --show are image-mode options.")
    if args.image is not None and not (args.output or args.show or args.json):
        args.output = Path("outputs/detection.jpg")
    if args.target_preview and (args.camera is None or not args.model or args.preview_only):
        cli.error("--target-preview requires --camera and --model with detection enabled.")
    if args.stable_frames < 2:
        cli.error("--stable-frames must be at least 2.")
    if args.auto_paper and not (args.preview_only or args.target_preview):
        cli.error("--auto-paper requires --preview-only or --target-preview.")
    if args.paper_mm and (args.camera is None or not (args.preview_only or args.target_preview)
                          or not all(math.isfinite(v) and 0 < v <= 10000 for v in args.paper_mm)):
        cli.error("--paper-mm needs two positive dimensions up to 10000 mm and camera preview mode.")
    return args


def draw_detections(cv2, frame, detections):
    for item in detections:
        x1, y1, x2, y2 = item.bbox_xyxy
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 190, 40), 2)
        cx, cy = map(round, item.pixel_center)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(
            frame, f"{item.label} {item.confidence:.0%}",
            (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
            0.48, (40, 190, 40), 2, cv2.LINE_AA,
        )
    return frame


def run_camera(cv2, args, detector):
    from .target import TargetPreview
    from .paper import Paper
    paper = Paper(*args.paper_mm) if args.paper_mm else None
    if args.auto_paper:
        from .board import Board
        paper = Board()
    preview = TargetPreview(args.stable_frames) if args.target_preview else None
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open camera. Check permissions or try --camera 1.")
        print("Camera opened. Click the preview window and press Q or Esc to quit.")
        if paper:
            def on_mouse(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    paper.click(x, y)

            cv2.namedWindow("MedBox Vision", cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback("MedBox Vision", on_mouse)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera opened but did not return a frame.")
            if args.auto_paper:
                paper.update(frame)
            point = None
            if detector is not None:
                detections = detector.detect(frame)
                draw_detections(cv2, frame, detections)
                if preview:
                    point = preview.draw(cv2, frame, detections)
            if paper:
                paper.draw(frame, point)
            cv2.imshow("MedBox Vision", frame)
            key = cv2.waitKey(1) & 0xFF
            if paper and key in (ord("r"), ord("R")):
                paper.reset()
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty("MedBox Vision", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_image(cv2, args, detector):
    source = args.image
    if not source.is_file():
        raise FileNotFoundError(f"Image not found: {source}")
    frame = cv2.imread(str(source))
    if frame is None:
        raise RuntimeError(f"OpenCV could not read image: {source}")
    height, width = frame.shape[:2]
    detections = detector.detect(frame)
    draw_detections(cv2, frame, detections)
    print(f"Found {len(detections)} object(s).")
    for item in detections:
        print(f"  {item.label}: {item.confidence:.1%}, pixel center {item.pixel_center}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), frame):
            raise RuntimeError(f"Could not write annotated image: {args.output}")
        print(f"Annotated image: {args.output}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "source": str(source),
            "image_width": width,
            "image_height": height,
            "model": "MedBox carton" if args.model else "TorchVision SSDLite320 MobileNet V3 (COCO pretrained)",
            "confidence_threshold": args.confidence,
            "coordinate_system": "image_pixels_only",
            "detections": [item.as_dict() for item in detections],
        }, indent=2), encoding="utf-8")
        print(f"Detection data: {args.json}")
    if args.show:
        try:
            cv2.imshow("MedBox Vision", frame)
            cv2.waitKey(0)
        finally:
            cv2.destroyAllWindows()


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        import cv2
        detector = None
        if not args.preview_only:
            print("Loading carton model..." if args.model else "Loading pretrained model (first run may download model weights)...")
            from .detector import ObjectDetector
            detector = ObjectDetector(args.confidence, checkpoint=args.model)
        if args.camera is not None:
            run_camera(cv2, args, detector)
        else:
            run_image(cv2, args, detector)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"MedBox error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
