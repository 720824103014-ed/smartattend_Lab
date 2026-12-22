# SmartAttend — Consolidated Weekly Progress Report

> **Project**: SmartAttend (Hostel Mess & Room Face Recognition Attendance System)
> **Platforms**: Android Mobile & Windows Desktop (Flutter) + FastAPI / Supabase PostgreSQL (Render)
> **Report Type**: 4-Week Engineering Progress & Lab Record

---

## Executive Summary

Over four weekly milestones, SmartAttend progressed from secure authentication and camera capture interfaces to an offline-first incremental sync engine and a sub-second, low-light-capable ArcFace recognition pipeline. All changes were engineered to preserve existing student enrolment data (**zero re-enrolment**), prioritize precision over false accepts, and remain free of committed secrets or face imagery.

| Metric / Deliverable | Verified Result |
| --- | --- |
| Static Analysis (`dart analyze lib test`) | `No issues found!` |
| Automated Flutter Tests (`flutter test --no-pub`) | **19 passed** |
| 1:N Matching Benchmark (`FastArcFaceGallery`) | **< 250 ms** (5,000 students / 25,000 templates) |
| Live Render Health Check (`/health`) | `HTTP/1.1 200 OK` |
| Android Release Build (`SmartAttend-Android.apk`) | `168,041,912` bytes (~160.3 MB) |
| Windows Release Bundle (`SmartAttend-Windows.zip`) | `71.3 MB` |
| Migrated Hostel Dataset | 2 campuses, 10 hostels, 360 students, 1,438 templates, 77 rooms |

---

## Weekly Progress Breakdown

### Week 1 — Experiment 01: Login, Session Bootstrap, and Role-Based Landing
- **Aim**: Build a secure login and API bootstrap layer connecting Flutter clients to the FastAPI backend on Render with Supabase PostgreSQL.
- **Key Work**:
  - Removed hardcoded JWT and seeded account password fallbacks; backend refuses to start if required secrets are missing.
  - Configured SQLAlchemy SSL connections (`pool_size=5`, `max_overflow=5`) for Supabase Session Pooler.
  - Increased client timeout to `>= 90s` to accommodate Render free-tier cold starts.
  - Implemented role-based landing routing for Admin, Mess Warden, and Room Warden.
- **Code Artifacts**: `Experiment_01_Login_and_Landing/main.dart`, `login_screen.dart`, `api_service.dart`.

### Week 2 — Experiment 02: Layout, Camera Controls, and Event Listeners
- **Aim**: Deliver reliable live camera scanning UIs for mess and room attendance with low-light hardware/software aids and runtime threshold control.
- **Key Work**:
  - Fixed `FormatException: Image bytes could not be decoded` by removing fragile live PNG round-trips, guarding empty/corrupt frames, and preventing overlapping captures.
  - Configured Mess Warden Auto-Scan to use the rear camera by default on Android.
  - Added Android Flash/Torch toggle + auto-exposure boost and Windows soft white screen fill-light.
  - Added a persistent Warden Threshold Settings dialog for runtime tuning without app rebuilds.
- **Code Artifacts**: `Experiment_02_Layout_and_Event_Listeners/warden_verification_screen.dart`, `room_attendance_scan_screen.dart`, `threshold_settings_dialog.dart`.

### Week 3 — Experiment 03: Local Database, Incremental Sync, and Session Storage
- **Aim**: Replace heavy 60-second full downloads with offline-first SQLite storage and scalable incremental synchronization.
- **Key Work**:
  - Switched `/sync/bundle` to paginated, GZip-compressed compact base64 embedding payloads.
  - Implemented optimistic SQLite attendance writes with duplicate meal/date guards and background upload queuing.
  - Migrated local PostgreSQL dataset to Supabase (`360` students, `1,438` face templates, `84` meal logs, `77` rooms, `292` room assignments).
  - Prepared optional `pgvector` HNSW duplicate-check support for scaling toward 5,000+ students.
- **Code Artifacts**: `Experiment_03_Database_and_Session_Storage/app_database.dart`, `sync_service.dart`, `room_sync_service.dart`, `pubspec_dependencies.yaml`.

### Week 4 — Experiment 04: Face Pipeline, Low-Light Enhancement, and Liveness Alerts
- **Aim**: Improve recognition speed, accuracy, and night-time usability with zero re-enrolment.
- **Key Work**:
  - Fixed mixed-dimension gallery bug so ArcFace matching runs consistently across all eligible templates; un-upgraded legacy templates fall back to manual verification.
  - Added strict threshold + second-best margin check and multi-frame confirmation requirement.
  - Added `ArcFaceWorkerIsolate` with XNNPACK delegate and `FastArcFaceGallery` (`Float32List` dot products).
  - Enabled `FaceDetectionMode.fast` with adaptive gamma + 4×4 Y-channel CLAHE triggered automatically when `meanLuma < 85`.
  - Added quality gating (blur, dark, pose/tilt, tiny face, multi-face) and heuristic liveness alerts against printed photos and phone screens.
  - Provided `face_dataset_evaluator.dart` for empirical FAR/FRR calibration on consented test photos.
- **Code Artifacts**: `Experiment_04_Face_Pipeline_and_Alerts/face_embedding_service.dart`, `face_quality_and_liveness.dart`, `face_dataset_evaluator.dart`, `pubspec_dependencies.yaml`.

---

## Known Limits & Next Steps
- **Threshold Calibration**: Default strict thresholds (e.g., `0.83` / `0.87`) should be calibrated with `face_dataset_evaluator.dart` on real consented day and night student photos to balance false accepts and false rejects.
- **Liveness Scope**: RGB/software liveness heuristics reduce casual spoofing but cannot match dedicated IR/depth hardware sensors.
- **Legacy Templates**: Any student enrolled solely with older non-ArcFace templates will require manual verification until optionally re-enrolled.
- **Hosting Tier**: Render free tier sleeps after inactivity; upgrading to an always-on instance removes cold-start delays.
