# Experiment 01 — Login, Session Bootstrap, and Role-Based Landing

## Aim
Design and implement the SmartAttend entry point, authenticated login flow, and API client bootstrap connecting the Flutter mobile/desktop client to the FastAPI backend on Render with Supabase PostgreSQL.

## Algorithm
1. Initialize the Flutter application (`main.dart`) with local database setup, theme configuration, and session restoration.
2. Render the role-aware login screen (`login_screen.dart`) supporting Admin, Mess Warden, and Room Warden accounts.
3. Validate user input (non-empty username/password) before issuing authentication requests.
4. Send credentials over HTTPS via `api_service.dart` with a `>= 90s` timeout to tolerate Render free-tier cold starts.
5. On successful authentication, persist the JWT token and user role metadata locally without storing plaintext passwords in source code.
6. Route the authenticated user to their role-specific landing screen (Admin Dashboard, Mess Warden Auto-Scan, or Room Warden Attendance).
7. Handle network errors, invalid credentials, and cold-start wake-up states with clear user-facing status feedback.

## Included Code Files
- `main.dart` — Application entry point, dependency setup, and initial route resolution.
- `login_screen.dart` — Login UI, validation, loading/cold-start states, and role-based navigation.
- `api_service.dart` — HTTP client wrapper managing JWT authentication, extended cold-start timeouts, and structured error handling.

## Result
The login and landing flow successfully authenticates users against the FastAPI backend (`GET /health` returning `HTTP 200 OK`), handles Render cold starts without premature timeouts, and routes each role to the appropriate SmartAttend workspace. No hardcoded credentials or secrets are stored in this repository.
