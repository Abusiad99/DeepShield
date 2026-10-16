# Architecture Diagram — DeepShield (AI + Cloud Computing)

> **Training-ready update (October 2026):** the AI part was rebuilt for
> real CIC-IDS-2017 training — 77 flow features, 8 classes, leakage-
> resistant block split, JSON preprocessing fitted on training data, a
> validation-calibrated attack threshold, self-verifying artifacts in
> `models/` (no trained model is shipped; the app reports "not trained"
> and returns 503 until one exists), and a new live/pcap path
> (`src/live.py`). The current pipeline is described in the main README
> ("Architecture") and in [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md);
> the cloud part below is unchanged.
>
> **Audit update (October 2026):** behaviour changes relevant to this
> diagram — (1) the AI pipeline now scores one 10-row window per row of
> the uploaded file and averages the results (previously only the last 10
> rows were used); (2) alerts, like the Firestore upload, are now sent on
> a background thread; (3) the Firestore transaction reads both counter
> documents before writing (required by Firestore) and a retried upload
> re-writes the same prediction document instead of creating duplicates;
> (4) `/api/cloud/health` reports `"unavailable"` (not `"disabled"`) when
> Firestore is enabled but cannot be initialised. Details:
> [`AUDIT_REPORT.md`](AUDIT_REPORT.md).


This document is the required **Architecture Diagram** deliverable. It
shows how the two integrated technologies — **AI** (LSTM intrusion
classifier) and **Cloud Computing** (Google Cloud Firestore) — interact
with the rest of the system.

## 1. System Overview

```
                                   ┌───────────────────────────┐
                                   │        Client               │
                                   │  (browser form / curl / CI)  │
                                   └──────────────┬────────────┘
                                                  │ HTTP (multipart CSV)
                                                  ▼
                          ┌─────────────────────────────────────────┐
                          │              Flask app (app.py)          │
                          │   GET /            POST /analyze          │
                          │   GET /health       POST /predict           │
                          └──────────────┬──────────────┬─────────────┘
                                         │              │
                     AI inference        │              │  cloud APIs (new)
                     (existing)          ▼              ▼
                    ┌──────────────────────┐   ┌──────────────────────────┐
                    │  src/pipeline.py       │   │  src/cloud_api.py          │
                    │  src/cleaning.py        │   │  (Flask Blueprint)           │
                    │  src/encoding.py         │   │  GET /api/cloud/health         │
                    │  src/scaling.py           │   │  GET /api/cloud/history          │
                    │  src/sequence_builder.py   │   │  GET /api/cloud/statistics         │
                    │  src/predict.py              │   │  GET /api/cloud/analytics            │
                    └──────────┬───────────────┘   └───────────────┬──────────────────┘
                               │                                    │
                               ▼                                    ▼
                    ┌────────────────────┐               ┌───────────────────────────┐
                    │   LSTM model (AI)    │               │  ICloudPredictionService     │
                    │   models/model.keras   │               │  (src/cloud/interfaces.py)     │
                    │   + scaler + encoder     │               │  <<abstract interface>>          │
                    └────────────────────┘               └───────────────┬───────────────┘
                               │                                          │ implements
                    prediction result                    ┌────────────────┴─────────────────┐
                    (class, confidence,                   │                                    │
                     risk_score)                           ▼                                    ▼
                               │                ┌───────────────────────────┐   ┌───────────────────────────┐
                               │                │ FirestoreCloudPrediction-    │   │  NullCloudPredictionService   │
                               │                │ Service                        │   │  (src/cloud/null_service.py)    │
                               │                │ (src/cloud/firestore_service.py) │   │  - safe no-op fallback             │
                               │                │ - retry_with_backoff() on         │   │  - used when Firestore is           │
                               │                │   every read/write                  │   │    disabled / not installed /         │
                               │                │ - transactional aggregate              │   │    unreachable                          │
                               │                │   counters                               └───────────────────────────┘
                               ▼                └───────────────┬────────────────┘
                    ┌────────────────────┐                     │ network (HTTPS/gRPC)
                    │  SQLite (local)       │                     ▼
                    │  database/deepshield.db │        ┌───────────────────────────────┐
                    │  src/db.py                │        │   Google Cloud Firestore         │
                    │  - ALWAYS written,           │        │   predictions/{auto-id}            │
                    │    synchronously                │        │   aggregates/summary                 │
                    │  - source of truth for          │        │   daily_stats/{YYYY-MM-DD}             │
                    │    the dashboard                  │        └───────────────────────────────┘
                    └────────────────────┘
```

## 2. Request Sequence — a single `/predict` call

```
Client          Flask (app.py)      AI pipeline        SQLite (db.py)   Cloud thread        Firestore
  │  POST /predict    │                   │                   │                │                  │
  ├──────────────────►│                   │                   │                │                  │
  │                   │ predict_from_csv()│                   │                │                  │
  │                   ├──────────────────►│                   │                │                  │
  │                   │  (class, conf,    │                   │                │                  │
  │                   │   risk_score)     │                   │                │                  │
  │                   │◄──────────────────┤                   │                │                  │
  │                   │ save_prediction() │                   │                │                  │
  │                   ├───────────────────┼──────────────────►│                │                  │
  │                   │  OK (row id)      │                   │                │                  │
  │                   │◄──────────────────┼───────────────────┤                │                  │
  │  200 JSON result  │                   │                   │                │                  │
  │◄──────────────────┤                   │                   │                │                  │
  │                   │ spawn background thread ───────────────────────────────►│                  │
  │                   │  (response already sent to client -- upload is async)   │  save_prediction()│
  │                   │                   │                   │                ├─────────────────►│
  │                   │                   │                   │                │  retry x3 on      │
  │                   │                   │                   │                │  failure, then     │
  │                   │                   │                   │                │  give up + log      │
  │                   │                   │                   │                │◄─────────────────┤
```

Key property: **the client never waits on Firestore.** The HTTP
response is sent as soon as the local SQLite write completes; the
Firestore upload happens on a daemon thread afterward. If Firestore is
slow, down, or misconfigured, the client experience is completely
unaffected — this is the graceful-fallback design applied to latency,
not just to failures.

## 3. Firestore Data Model

```
predictions (collection)
└── {auto-id} (document)
     ├── filename: string
     ├── predicted_class: string
     ├── confidence: number
     ├── risk_score: number
     ├── should_alert: boolean
     ├── timestamp: string (ISO-8601)
     ├── probabilities: map
     └── created_at: server timestamp

aggregates (collection)
└── summary (document)                 <- updated transactionally on every write
     ├── total_predictions: number
     ├── total_attacks: number
     ├── total_alerts: number
     ├── by_class: map<string, number>
     └── updated_at: server timestamp

daily_stats (collection)
└── {YYYY-MM-DD} (document)            <- updated transactionally on every write
     ├── date: string
     ├── total: number
     ├── attacks: number
     └── updated_at: server timestamp
```

Maintaining `aggregates/summary` and `daily_stats/{date}` transactionally
on every write means `/api/cloud/statistics` and `/api/cloud/analytics`
are O(1) document reads, not a full collection scan — this matters
because Firestore bills and rate-limits per document read.

## 4. Why This Satisfies "AI + Cloud Computing" Integration

- **AI**: an LSTM model trained by `src/train.py` on the CIC-IDS-2017 dataset
  (`models/model.keras` + verified artifacts, created by your training run) performs the actual
  classification — this is not a rules engine or a stub.
- **Cloud Computing**: Google Cloud Firestore is a genuine managed
  cloud database (not a local emulator in production) accessed over
  the network via the official `firebase-admin` SDK, with real cloud
  concerns handled explicitly — authentication via service-account
  credentials, retries for transient network failures, and
  eventual-consistency-aware transactional writes.
- **Integration point**: the AI pipeline's *output* (the prediction) is
  what flows into the cloud layer — the two technologies are wired
  together through the request/response and background-upload data
  flow shown above, not merely present in the same repository.
