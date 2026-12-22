# Experiment 04 — Face Recognition Pipeline, Low-Light Enhancement, and Liveness Alerts

## Aim
Build a fast, conservative, cross-platform face recognition pipeline using ArcFace embeddings, `Float32List` dot-product matching, automatic low-light enhancement, quality/liveness gating, and offline dataset evaluation to minimize false accepts while keeping scans under 1 second.

## Algorithm
1. Capture a raw/canonical frame and reject empty or corrupt buffers before decoding.
2. Measure mean luminance; if the frame is dark (`meanLuma < 85`), apply adaptive gamma correction and 4×4 Y-channel CLAHE enhancement before detection (no re-enrolment required).
3. Detect faces using `FaceDetectionMode.fast`, rejecting frames with zero faces, multiple faces, extreme tilt, tiny bounding boxes, or excessive blur (`blur < 18.0`).
4. Run anti-spoofing / liveness heuristics (`face_quality_and_liveness.dart`) to flag likely printed photos or phone-screen replays.
5. Align and preprocess faces identically on Windows enrolment and Android verification, then extract ArcFace embeddings in a background worker isolate with XNNPACK acceleration (`face_embedding_service.dart`).
6. Match against pre-normalized `Float32List` gallery vectors; accept only when the top cosine similarity meets the strict threshold **and** beats the second-best candidate by a clear margin across consecutive frames.
7. Trigger clear UI alerts for low quality, low light, spoof suspicion, ambiguity, or unrecognized faces, offering manual verification recorded explicitly as manual.
8. Evaluate false accept rate (FAR) and false reject rate (FRR) on consented photo datasets using `face_dataset_evaluator.dart` to calibrate thresholds empirically.

## Included Code Files
- `face_embedding_service.dart` — Canonical frame preprocessing, isolate-based ArcFace inference, and `FastArcFaceGallery` (`Float32List` 1:N matcher).
- `face_quality_and_liveness.dart` — Low-light detection/enhancement, blur/pose/multi-face gating, and heuristic liveness checks.
- `face_dataset_evaluator.dart` — Offline evaluation utility reporting FAR/FRR metrics for threshold calibration.
- `pubspec_dependencies.yaml` — Key ML, vision, and image-processing dependencies used by this module.

## Result
The optimized pipeline passed static analysis (`dart analyze lib test`: `No issues found!`) and all 19 Flutter unit/widget tests, with `FastArcFaceGallery` matching 5,000 synthetic students (25,000 templates) in under 250 ms. Heuristic liveness checks deter basic spoofing but are not a replacement for dedicated hardware depth/IR sensors, and final thresholds should be calibrated on consented day/night student photos.
