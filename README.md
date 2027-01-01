# MedBox Autonomous — AI Vision MVP (v0.1)

A hardware-independent Python computer-vision starter for MedBox. It supports
webcam preview, pretrained object detection, and image annotation/JSON output.
No robotic arm, cloud account, medication, GPU, or ROS installation is required.

**Important:** The pretrained SSDLite model recognizes general COCO objects, such
as a bottle, cup, or person. It is NOT trained to recognize specific medications,
and may not recognize cartons at all. The next sprint is our custom carton model.
All coordinates are image pixels, not robot coordinates. This is a lab
prototype, not a medication-dispensing system.

## A. Get set up on Windows

1. Install Git (https://git-scm.com/download/win), 64-bit Python 3.11
   (https://www.python.org/downloads/) and VS Code (https://code.visualstudio.com/).
   During Python installation, enable the command-line launcher; reopen PowerShell.
2. Clone the repository (or open the cloned folder via GitHub Desktop).
   If you have already cloned it, skip the first command.

```powershell
git clone https://github.com/Goorangatang/medbox-autonomous.git
cd medbox-autonomous
```

3. Open the cloned folder in VS Code (File > Open Folder). If you cloned before
   the starter was committed, run `git pull origin main` first.
4. Open a terminal in VS Code, and create a virtual environment. The following
   commands use its Python executable directly, so PowerShell script execution
   policy does not need to change.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If PyTorch installation fails, use the official PyTorch installation selector
(https://pytorch.org/get-started/locally/) for Windows, pip, Python and CPU. Install
the matching torch/torchvision wheels in the virtual environment, and then rerun
the requirements command. The first model run downloads standard model weights
from the official TorchVision host, so internet access is needed once.

## B. Test your camera first

```powershell
.\.venv\Scripts\python.exe -m vision --camera 0 --preview-only
```

Press Q or Esc to close. If no camera is found, try `--camera 1`, close other apps
that use the webcam, and check Windows Settings > Privacy & security > Camera.

## C. Run the first AI object detector

Place a bottle or cup in front of the webcam (these are general COCO classes).
Try a well-lit scene with little clutter.

```powershell
.\.venv\Scripts\python.exe -m vision --camera 0 --confidence 0.5
```

A green bounding box and model confidence appear over detected objects. A red
dot marks each box's pixel center. CPU inference may be slower than the camera
frame rate. The center is not an approved grasp point.

## D. Test a still image

Save your own photo as `test.jpg` in this project's root (or change the path).

```powershell
.\.venv\Scripts\python.exe -m vision --image test.jpg --output outputs/detection.jpg --json outputs/detections.json
```

The output files contain the annotated photo and structured predictions. Nothing
is saved automatically from the webcam.

## E. Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests verify the model-independent prediction filtering and command-line setup.
They need no webcam or PyTorch. The JPEG test uses OpenCV when available.
The tests do not measure model accuracy. GitHub Actions runs the same smoke tests after a push.

## Prepare phone photos for annotation

Put your own photos in `datasets/raw/phone/`. Subfolders are included.
From the project root with your virtual environment active, run

```cmd
python -m pip install -r requirements-phone.txt
python -m machine_learning.prepare_phone
```

The tool creates JPEG copies under `datasets/prepared/phone/` and leaves the
original HEIC, HEIF, JPEG and PNG files untouched. It uses the primary image,
applies orientation, removes embedded metadata and limits the long side to
1600 pixels. Check for visible identifying information before sharing photos.
The filename is based on the original file content so repeat runs reuse copies.
Only byte-identical duplicates are skipped. Check report.jsonl for the current
input list and any errors. Previous outputs remain if you remove an original.
Label the prepared JPEGs, keeping their filenames and dimensions unchanged.

## Label prepared phone images

Close any other labeling window first. After adding photos to the raw phone
folder, run both commands from the project root with your environment active.

```cmd
python -m machine_learning.prepare_phone
python -m machine_learning.label
```

The window uses the latest preparation report and skips byte-identical duplicates.
Use one class, **carton**, for all target medication cartons. Drag a tight
rectangle around the visible extent of each carton, including tilted ones.
Leave unrelated items unlabeled. Use Backspace to undo the last box.

- Press Enter after drawing every carton on an image.
- Press N to confirm a scene with zero targets. Use the button if Caps Lock is on.
- Right arrow skips a photo. Left arrow goes back. Use Skip for uncertain scenes.
- Close the window to pause. Drawn boxes are saved immediately in
  `datasets/annotations/progress.json`. Reopen to resume at the first pending photo.
- When every image is reviewed, the tool writes `datasets/annotations/cartons.coco.json`.
  Editing a box marks that photo pending again and removes the outdated export.
  Back up the prepared images and annotations together. They stay local under
  the ignored datasets directory. Keep the current raw photos in place when
  adding new photos so they remain part of the preparation report.

## Capture a carton dataset

Close the detector first. Run this from the repository root with the same virtual environment.

```cmd
python -m machine_learning.capture_dataset --camera 0
```

Click the preview, tap **Space** once per photo, then **Q** or **Esc** to exit.
The green counter is only on the preview. Each run that saves images creates
a separate folder under `datasets/raw/`. Git ignores that folder. Keep your
own backup and keep faces, personal labels and prescriptions out of frame.

Start with 20 photos. Try 10 single-carton scenes, 5 with several cartons,
and 5 without any cartons. Move the objects between shots. Review the JPEGs
for sharpness and framing before collecting more. Use different lighting
and layouts across sessions and reserve whole sessions for validation and testing.
See the [dataset plan](docs/dataset-plan.md) for annotation guidance.

## F. Keep your changes in GitHub

Create a development branch for new work and push it for review. Do not commit
real prescription information, private images, credentials, or large model weights.

```powershell
git switch -c feature/vision-experiments
git status
# After editing, add only the files you intend to share.
git add vision tests docs
git commit -m "Improve MedBox vision prototype"
git push -u origin feature/vision-experiments
```

Open a pull request in GitHub to review the change before merging.

## Structure

- `vision/__main__.py` — webcam / image CLI and visualization
- `vision/detector.py` — replaceable PyTorch inference adapter
- `vision/detections.py` — hardware-independent output structure
- `tests/` — unit tests
- `docs/dataset-plan.md` — next sprint: custom carton model
- `.github/workflows/tests.yml` — automated unit tests

## Train and test your carton detector

After the labeling app confirms all photos are reviewed, close it. Keep your
prepared photos, report and annotations in place. From the project root with
the virtual environment active, run these commands one at a time.

```cmd
python -m machine_learning.train --check
python -m machine_learning.train --epochs 10
python -m vision --camera 0 --model models/carton/best.pth --confidence 0.5
```

The check prints photo, box and negative counts. Verify these against your
collection before training. It checks file consistency but cannot tell whether
you drew the right boxes. Keep one backup of your local datasets directory.

The default webcam command still uses general SSDLite. The custom detector
uses a pretrained Faster R-CNN MobileNetV3 320 FPN with a frozen backbone
and a new two-class predictor (background and carton). It downloads pretrained
weights once and selects CUDA when available, otherwise CPU. Use --cpu to
force CPU. The smoke test uses synthetic examples and downloads weights
when Torch is installed.

The seeded split reserves about 15% each for validation and testing, separately
for positives and negatives. Similar photos from a single session can cross
splits. Treat scores as preliminary and try a fresh webcam scene. Select the
checkpoint by validation F1 at confidence 0.5 and IoU 0.5. The held-out test
uses the same thresholds. Results, filenames and weights stay in models/carton.
Back up that folder before retraining because each run replaces the files.
Only load your own trusted weights.

This experiment detects cartons. It cannot verify a drug, dose, or grasp point.
Keep physical dispensing disconnected.

## Preview a steady carton center

From the activated Windows environment, run

```bat
python -m vision --camera 0 --model models/carton/best.pth --confidence 0.30 --target-preview
```

Keep the camera fixed and place one empty carton fully in view. After four
consecutive detections with little center movement, a cyan cross marks the
median center in pixels from the top left. Check the long thin carton on both
faces. Move it, remove it, or introduce a second detected carton and check
that the cross clears. Press Q or Esc to exit.

The threshold is for experimentation. A stationary false detection can also
produce a cross. This preview cannot assess suction, depth, or robot reach.
It sends no commands. Calibration will depend on the final camera mounting.

Use --stable-frames 5 to restore the previous window. This setting affects
the preview only.

## Practice with a sheet of paper

Fix the webcam in place. Tape a US Letter sheet flat in landscape orientation.
For other sheets use the actual visible width and height in millimeters.

```bat
python -m vision --camera 0 --preview-only --paper-mm 279.4 215.9
python -m vision --camera 0 --model models/carton/best.pth --confidence 0.30 --target-preview --paper-mm 279.4 215.9
```

Run one command at a time. Click top left, top right, bottom right, bottom left
in the video. X increases right and Y down. Click a measured mark on the paper
to check the reading, e.g. 100 mm right and 50 mm down from the top left.
Try several marks. R resets the mapping. Q exits. Repeat after moving the
camera or paper and on each launch.

The second command also projects a steady center onto the paper plane.
Raised objects, lens distortion and inaccurate clicks can shift the result.
These are practice readings only. Robot coordinates require separate calibration
with the installed camera, robot base and pickup height.

## Automatic calibration with MedBox Letter v1

Print MedBox-Letter-v1.pdf at actual size on US Letter, landscape. To regenerate
the PDF only, install reportlab and run `python make_sheet.py` from the project
root. Verify both 100 mm scales with a ruler before trusting the dimensions.

```bat
python -m vision --camera 0 --preview-only --auto-paper
```

Place the sheet flat on a rigid backing. Tilt is OK. Show all seven markers.
Four outer markers define the mapping each frame. The inner A, B and C
markers independently report measured minus expected coordinates in mm.
All three are at X = 140 mm with Y = 50, 108 and 170 mm respectively.
Positive Y means below the expected point in print orientation. If a check
is hidden, move closer or improve lighting. Losing a corner clears the map.
A uniform print scaling error can go unnoticed by the internal checks.

For the optional carton overlay, replace --preview-only with
`--target-preview --model models/carton/best.pth --confidence 0.30`.
Keep the corners visible. This maps the printed plane only. The printed
checks do not establish robot alignment or accuracy on a raised carton.
