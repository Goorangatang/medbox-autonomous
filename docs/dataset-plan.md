# Next sprint: MedBox carton detection

The initial detector was pretrained on general-purpose COCO categories. It does not
identify medication SKUs or guarantee recognition of medication cartons.

1. Collect 200–500 photos of several *dummy* cartons. Include multiple angles,
   lighting conditions, empty backgrounds, partial occlusion, and other objects.
2. Use CVAT to label a bounding box around every eligible carton. For the first
   custom detector, use one class: `carton`. Do not confuse appearance with product identity.
3. Export COCO detection annotations. Keep photos and annotations in a separate
   controlled dataset store; never commit personal information, prescriptions,
   secrets, or patient data.
4. Split by capture session into train, validation and held-out test sets, not by
   random adjacent video frames. Record dataset version and label definitions.
5. Fine-tune a lightweight model in PyTorch. Record training configuration,
   model/weight licensing, and held-out precision, recall, and latency.
6. Compare failure cases before integrating. A confidence score is not a
   calibrated guarantee of correctness; it must not authorize dispensing.
7. Later, add camera-to-robot calibration, collision checks, barcode identity,
   weight verification, authorization and fail-closed handling. Test on dummy
   material only.

## Definition of done for sprint 1
- Webcam preview works.
- Pretrained model detects at least one supported everyday object, such as a
  bottle or cup, in a saved photo and live webcam feed.
- Annotated image and JSON contain the expected pixel bounding boxes and scores.
- The code is committed, and the pure-Python tests pass.
- No robotic hardware or dispensing action is needed.
