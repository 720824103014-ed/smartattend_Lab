<div align="center">
  <img src="assets/banner.svg" alt="SmartAttend Weekly Progress & Lab Record Banner" width="100%" />

  <h1>SmartAttend — Weekly Progress & Lab Record</h1>
  <p><strong>AI-Powered Hostel Mess & Room Face Recognition Attendance System</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Flutter-Android%20%7C%20Windows-02569B?style=for-the-badge&logo=flutter&logoColor=white" alt="Flutter" />
    <img src="https://img.shields.io/badge/Backend-FastAPI%20%7C%20Python%203.14-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/Database-Supabase%20PostgreSQL-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white" alt="Supabase" />
    <img src="https://img.shields.io/badge/ML-ArcFace%20%7C%20TFLite%20XNNPACK-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="ArcFace" />
    <img src="https://img.shields.io/badge/Tests-19%20Passed-2E7D32?style=for-the-badge" alt="Tests Passed" />
  </p>
</div>

---

## Project Overview

**SmartAttend** is a cross-platform (Android & Windows) hostel attendance system designed for **Mess Wardens**, **Room Wardens**, and **Hostel Administrators**. It uses on-device ArcFace face recognition with offline-first SQLite synchronization to verify students quickly, safely, and accurately—even in low-light night-time conditions—without requiring student re-enrolment.

> **Standalone Lab Record**: This repository documents the 4-week engineering progress, architecture diagrams, source snapshots, and verification results for SmartAttend without altering the active application repositories.

---

## Process Roadmap

<div align="center">
  <img src="assets/process_roadmap.svg" alt="SmartAttend 4-Week Process Roadmap" width="100%" />
</div>

---

## System Architecture

<div align="center">
  <img src="assets/architecture_diagram.svg" alt="SmartAttend System Architecture" width="100%" />
</div>

---

## Experiments Index

| Exp # | Module / Folder | Focus Area | Key Artifacts |
| :---: | --- | --- | --- |
| **01** | [`Experiment_01_Login_and_Landing/`](Experiment_01_Login_and_Landing/README.md) | Login, JWT Auth, Cold-Start Handling & Role Routing | `main.dart`, `login_screen.dart`, `api_service.dart` |
| **02** | [`Experiment_02_Layout_and_Event_Listeners/`](Experiment_02_Layout_and_Event_Listeners/README.md) | Scanning UIs, Rear Camera, Torch/Fill-Light & Threshold Controls | `warden_verification_screen.dart`, `room_attendance_scan_screen.dart`, `threshold_settings_dialog.dart` |
| **03** | [`Experiment_03_Database_and_Session_Storage/`](Experiment_03_Database_and_Session_Storage/README.md) | Offline-First SQLite, Incremental Sync & GZip Bundles | `app_database.dart`, `sync_service.dart`, `room_sync_service.dart` |
| **04** | [`Experiment_04_Face_Pipeline_and_Alerts/`](Experiment_04_Face_Pipeline_and_Alerts/README.md) | ArcFace Isolate, CLAHE Low-Light, Liveness & Evaluation | `face_embedding_service.dart`, `face_quality_and_liveness.dart`, `face_dataset_evaluator.dart` |

---

## Complete Weekly Progress Report

Read the consolidated engineering report covering all four weeks, benchmark metrics, release artifacts, and known limits:

- **[SmartAttend Weekly Progress Report](docs/SmartAttend_Weekly_Progress_Report.md)**

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Mobile & Desktop Client** | Flutter (Dart), Android & Windows targets |
| **On-Device ML & Vision** | ArcFace (TensorFlow Lite + XNNPACK), ML Kit Face Detection (`fast` mode), `Float32List` 1:N matcher, adaptive gamma + 4×4 Y-channel CLAHE |
| **Local Storage** | SQLite (offline-first optimistic writes & duplicate guards) |
| **Backend API** | FastAPI (Python 3.14.6), deployed on Render |
| **Cloud Database** | Supabase PostgreSQL (Session Pooler, SSL, optional `pgvector` HNSW) |
| **Verification** | `dart analyze`, Flutter unit/widget tests (19 passing), synthetic 5,000-student benchmark (< 250 ms) |

---

## Repository Structure

```text
SmartAttend-Lab-Record/
├── assets/
│   ├── banner.svg
│   ├── process_roadmap.svg
│   └── architecture_diagram.svg
├── docs/
│   └── SmartAttend_Weekly_Progress_Report.md
├── Experiment_01_Login_and_Landing/
│   ├── README.md
│   ├── main.dart
│   ├── login_screen.dart
│   └── api_service.dart
├── Experiment_02_Layout_and_Event_Listeners/
│   ├── README.md
│   ├── warden_verification_screen.dart
│   ├── room_attendance_scan_screen.dart
│   └── threshold_settings_dialog.dart
├── Experiment_03_Database_and_Session_Storage/
│   ├── README.md
│   ├── app_database.dart
│   ├── sync_service.dart
│   ├── room_sync_service.dart
│   └── pubspec_dependencies.yaml
├── Experiment_04_Face_Pipeline_and_Alerts/
│   ├── README.md
│   ├── face_embedding_service.dart
│   ├── face_quality_and_liveness.dart
│   ├── face_dataset_evaluator.dart
│   └── pubspec_dependencies.yaml
├── .gitignore
└── README.md
```

---

## Security & Privacy Notes
- No `.env` files, API keys, JWT secrets, database passwords, or `.db` files are committed.
- No student face images or biometric datasets are stored in this repository.
