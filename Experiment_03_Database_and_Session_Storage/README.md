# Experiment 03 — Local Database, Incremental Sync, and Session Storage

## Aim
Implement offline-first local SQLite persistence and delta-based synchronization for students, face templates, meal logs, and room assignments so the app avoids re-downloading the entire directory on every polling interval and scales cleanly toward 5,000+ students.

## Algorithm
1. Initialize local SQLite tables (`app_database.dart`) for students, ArcFace embeddings, meal attendance logs, room assignments, sync cursors, and queued offline writes.
2. Replace full-directory 60-second polling with incremental synchronization (`sync_service.dart` and `room_sync_service.dart`) triggered on app open, manual refresh, or delta updates.
3. Consume paginated, GZip-compressed `/sync/bundle` payloads containing compact base64-encoded embeddings to minimize bandwidth and memory usage.
4. Record attendance locally first using optimistic SQLite writes, preventing duplicate meal marks for the same student/meal/date window while queuing records for background upload.
5. Flush pending attendance logs to the backend API when connectivity is available and mark records synced only after server acknowledgment.
6. Preserve existing student and template records across updates so zero re-enrolment is required.

## Included Code Files
- `app_database.dart` — SQLite schema, optimistic attendance writes, duplicate guards, and sync cursor persistence.
- `sync_service.dart` — Incremental mess/student sync engine with paginated GZip bundle support.
- `room_sync_service.dart` — Room assignment and room attendance synchronization service.
- `pubspec_dependencies.yaml` — Key storage, database, and networking dependencies used by this module.

## Result
The app maintains fast offline-capable attendance logging and eliminates redundant full-table downloads. Sync and duplicate-handling tests pass within the 19-test Flutter suite, and the local store preserves existing student data (360 migrated students, 1,438 templates) without requiring re-enrolment.
