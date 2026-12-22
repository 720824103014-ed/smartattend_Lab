# Experiment 02 — Layout, Camera Controls, and Event Listeners

## Aim
Implement the interactive attendance scanning interfaces for both mess verification and room attendance, including responsive layouts, camera controls (rear camera, flash/torch, low-light fill light), adjustable match threshold settings, and non-overlapping frame capture event listeners.

## Algorithm
1. Initialize the live camera preview for mess attendance (`warden_verification_screen.dart`, defaulting to the rear camera on Android) and room attendance (`room_attendance_scan_screen.dart`).
2. Attach event listeners for meal selection, flash/torch toggle (Android), soft white screen fill-light (Windows), manual verification fallback, and threshold settings (`threshold_settings_dialog.dart`).
3. Guard frame capture with an in-flight lock so overlapping camera captures cannot corrupt image buffers or trigger decode errors.
4. Validate captured frame byte length and format before passing frames to the face detection and matching pipeline.
5. Retry transient bad frames a bounded number of times; if failures persist, show a clear status message and offer manual lookup instead of marking attendance.
6. Require consecutive matching frames before confirming identity, updating the UI state dynamically with match confidence, quality feedback, or "not recognised".
7. Persist warden-adjusted matching thresholds locally so changes apply immediately across scans without requiring student re-enrolment.

## Included Code Files
- `warden_verification_screen.dart` — Mess Warden Auto-Scan screen with meal selector, rear camera handling, torch/fill-light controls, live quality status, and manual verification fallback.
- `room_attendance_scan_screen.dart` — Room Warden scanning interface sharing the safe frame-capture and verification pipeline.
- `threshold_settings_dialog.dart` — Persistent runtime dialog allowing wardens to tune recognition thresholds during operation.

## Result
The scanning UIs respond cleanly to user events and live camera frames, eliminate overlapping-capture crashes (`FormatException: Image bytes could not be decoded`), provide low-light capture assistance on both Android and Windows, and allow manual fallback whenever recognition is uncertain.
