# Scope Lock — DeepShield: AI + Cloud Computing Integration

**Course:** Rapid Systems Integration (Summer 2026)
**Project:** DeepShield — Network Intrusion Detection with Cloud-Backed
Prediction Storage & Analytics
**Status:** LOCKED

---

## 1. Technologies Integrated

This project integrates **two** of the core technologies covered in the
course, as required by the project specification:

| # | Technology | Role in this project |
|---|---|---|
| 1 | **Artificial Intelligence (AI)** | A trained LSTM (Long Short-Term Memory) neural network classifies network traffic flows from the CIC-IDS-2017 dataset into 6 classes: `Normal`, `DDoS`, `PortScan`, `Brute Force`, `Web Attack`, `Other`. |
| 2 | **Cloud Computing** | Every prediction is automatically uploaded to **Google Cloud Firestore** — a real, managed NoSQL cloud database — via a dedicated cloud service layer with retry logic, transactional aggregate analytics, and graceful local fallback. |

## 2. Exact Features Locked for This Iteration

The following features define the Minimum Viable Product and are the
basis for grading. Any feature not listed here is explicitly **out of
scope** for this submission.

### In scope (built and verified)
1. **AI inference pipeline** — CSV upload → preprocessing → LSTM
   classification → risk score (0–100) → JSON/HTML response
   (`app.py`, `src/predict.py`, `src/pipeline.py`).
2. **Local persistence** — every prediction saved to SQLite
   (`src/db.py`), unaffected by cloud availability.
3. **Cloud persistence** — every prediction automatically uploaded to
   Firestore in the background, without blocking the HTTP response
   (`src/cloud/firestore_service.py`, `app.py:upload_prediction_to_cloud_async`).
4. **Cloud APIs** — `GET /api/cloud/health`, `/history`,
   `/statistics`, `/analytics` (`src/cloud_api.py`).
5. **Resilience** — retry-with-exponential-backoff on every Firestore
   call, and automatic graceful fallback to local SQLite data when
   Firestore is disabled, misconfigured, or unreachable
   (`src/cloud/retry.py`, `src/cloud/null_service.py`).
6. **Secure configuration** — all cloud credentials and settings
   provided via environment variables / a service-account file path,
   never hardcoded (`.env.example`, `src/config.py`).
7. **Clean architecture** — the app depends only on the abstract
   `ICloudPredictionService` interface, never a concrete backend
   (Dependency Inversion; `src/cloud/interfaces.py`).
8. **V&V** — an automated test suite covering the AI preprocessing
   pipeline, the local database, and the cloud service layer,
   including simulated failure/edge-case scenarios (`tests/`).

### Explicitly out of scope
- Real-time/streaming ingestion (the system is request/response, not a
  live packet-capture pipeline).
- User authentication / multi-tenant access control on the API.
- A hosted/public deployment (the deliverable is a runnable prototype;
  deployment configuration — Docker — is provided but not stood up on
  a public cloud endpoint).
- Alternative cloud backends (only Firestore is implemented; the
  interface is designed to allow others to be added later without
  touching `app.py`).

## 3. Deliverables Mapping

| PDF-required deliverable | Location in this repository |
|---|---|
| Architecture Diagram | `docs/ARCHITECTURE.md` |
| Functional Prototype (code) | Entire repository; entry point `app.py` |
| Functional Prototype (demo) | `docs/DEMO_GUIDE.md` (walkthrough script for a recorded/live demo) |
| V&V Report | `docs/VV_REPORT.md` |
| Final Reflection | `docs/FINAL_REFLECTION.md` |
| Scope Lock (this document) | `docs/SCOPE_LOCK.md` |

## 4. Change Control

Any feature added or removed after this document is finalized is a
scope change and must be reflected here with a dated note before it is
considered part of the graded deliverable. No changes have been made
since this scope was locked.
