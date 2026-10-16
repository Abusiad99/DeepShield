# DeepShield — LSTM Network Intrusion Detection (CIC-IDS-2017)

DeepShield is an intrusion detection system built around an **LSTM neural
network** trained on the public **CIC-IDS-2017** dataset. It classifies
network flows (CICFlowMeter features) into eight classes — `Normal`,
`DoS`, `DDoS`, `PortScan`, `Brute Force`, `Web Attack`, `Bot`, `Other` —
from uploaded CSV files, packet captures, or live traffic. It includes a
web UI, a JSON API, a Streamlit dashboard, SQLite history, optional
Email / Telegram / Firebase alerts and an optional Google Cloud Firestore
integration.

> **This repository includes the trained model** (`models/`, trained on the
> real CIC-IDS-2017 dataset). Clone → `.\setup.ps1` → `.\run.ps1` — no dataset
> and no training needed. The model version, training data summary and the
> test-set results measured by the training run are in
> [`models/model_manifest.json`](models/model_manifest.json) and
> [`outputs/evaluation/evaluation_report.md`](outputs/evaluation/evaluation_report.md).
> The dataset itself is not in the repository; it is only needed to retrain.

Course deliverables are in [`docs/`](docs/) (Scope Lock, Architecture,
V&V Report, Final Reflection, Demo Guide). Guides:
[Windows setup](docs/WINDOWS_SETUP_GUIDE.md) ·
[Training & evaluation](docs/TRAINING_GUIDE.md) ·
[Sharing the trained model](docs/MODEL_ARTIFACTS.md) ·
[Live detection](docs/REALTIME_DETECTION.md) ·
[GitHub publishing](docs/GITHUB_UPLOAD_GUIDE.md) ·
[Technical report](docs/TECHNICAL_REPORT.md).

---

## Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Repository structure](#repository-structure)
4. [Requirements](#requirements)
5. [Quick start (Windows PowerShell)](#quick-start-windows-powershell)
6. [Dataset](#dataset)
7. [Training and evaluation](#training-and-evaluation)
8. [Trained model artifacts](#trained-model-artifacts)
9. [Using DeepShield](#using-deepshield)
10. [How a prediction is made](#how-a-prediction-is-made)
11. [Configuration](#configuration)
12. [History, alerts, cloud, Docker](#history-alerts-cloud-docker)
13. [Tests](#tests)
14. [Troubleshooting](#troubleshooting)
15. [Known limitations](#known-limitations)
16. [Security notes](#security-notes)
17. [Dataset citation](#dataset-citation)

---

## Features

- **Real training pipeline** for CIC-IDS-2017 (`python -m src.train`):
  recursive dataset discovery, per-file validation with clear errors,
  NaN/Infinity/duplicate cleaning with counts, 77 flow features,
  leakage-resistant block split, preprocessing fitted on training data
  only, LSTM over consecutive flows, class-imbalance handling, early
  stopping, best checkpoint, **resume after interruption**, validation-
  calibrated attack threshold, full evaluation report.
- **Self-verifying model artifacts**: weights + preprocessing + manifest
  + checksums + consistency probe, saved atomically, auto-loaded and
  verified on start-up (also on other computers); never falls back to an
  untrained model.
- **Web UI** (`/`) and **JSON API** (`POST /predict`): every flow of an
  uploaded file is scored; file verdict, risk score, per-class flow
  counts, most suspicious rows, reliability/drift warnings, and a
  ground-truth comparison when the file has a `Label` column.
- **Live / pcap monitoring** (`python -m src.live`): packets → flows →
  the same CICFlowMeter features → model → database + alerts.
- **Dashboard** (`streamlit run dashboard.py`): model status and test
  metrics, history, live detections, evaluation plots and report.
- **Tolerant inputs**: CIC-IDS-2017, Java CICFlowMeter V4 and Python
  cicflowmeter column names; comma/semicolon/tab; UTF-8/BOM/Windows-1252.
- SQLite history, optional alerts and Firestore, Docker setup.

## Architecture

```
Training (offline, once)
  datasets/CIC-IDS-2017/**/*.csv
     └─ src/dataset.py      discover · validate · clean · map labels (per capture file)
        └─ src/splitting.py contiguous blocks → train / val / test (no shared flows)
           └─ src/scaling.py   clip · signed log · standardise (fit on TRAIN only)
              └─ src/sequence_builder.py  10-flow windows built per batch (low memory)
                 └─ src/model.py  LSTM(64) → LSTM(32) → Dense → softmax(8)
                    └─ src/train.py   fit · calibrate threshold (val) · evaluate (test)
                       └─ src/artifacts.py  save + verify → models/  (+ outputs/evaluation/)

Inference (app.py, src/predict.py, src/live.py)
  CSV upload / pcap / live interface ─► flow features (src/live.py uses cicflowmeter)
     ─► src/encoding.py   map names → model feature order, coverage + drift checks
     ─► saved preprocessing ─► LSTM ─► calibrated per-flow decision ─► file/live summary
     ─► SQLite history · alerts (background) · Firestore (optional) · dashboard
```

## Repository structure

```
DeepShield/
├── app.py                    Flask web UI + JSON API
├── dashboard.py              Streamlit dashboard
├── download_dataset.py       downloads MachineLearningCSV.zip into datasets/CIC-IDS-2017
├── setup.ps1 / train.ps1 / run.ps1   Windows PowerShell helpers
├── scripts/check_github_ready.ps1    read-only pre-publish check
├── scripts/enable_git_lfs.ps1        only for model files > 50 MB
├── requirements.txt          runtime + training dependencies
├── requirements-live.txt     + packet capture (scapy, cicflowmeter)
├── requirements-dev.txt      + pytest
├── datasets/CIC-IDS-2017/    put the real CSVs here (git-ignored, README inside)
├── models/                   trained model artifacts (committed)
├── outputs/                  evaluation reports of the shipped model (samples/ not committed)
├── src/
│   ├── config.py             all settings (overridable in .env)
│   ├── features.py           CIC-IDS-2017 schema + CICFlowMeter name aliases
│   ├── dataset.py            discovery, validation, loading
│   ├── splitting.py          leakage-resistant split
│   ├── scaling.py            JSON feature preprocessor
│   ├── sequence_builder.py   windows + memory-efficient Keras dataset
│   ├── model.py              LSTM + callbacks
│   ├── train.py              training command
│   ├── evaluate.py           metrics, reports, evaluation command
│   ├── artifacts.py          save / load / verify trained model
│   ├── verify_model.py       `python -m src.verify_model` (check models/ without the dataset)
│   ├── pipeline.py           shared data preparation and inference
│   ├── predict.py            model status + prediction (library + CLI)
│   ├── live.py               pcap / live capture / CICFlowMeter watch folder
│   ├── encoding.py, cleaning.py   label mapping, column resolution, CSV parsing
│   ├── db.py, alerts.py, logging_config.py, cloud_api.py, cloud/
├── templates/, static/       web UI
├── tests/                    pytest suite (unit / integration / smoke / real_dataset / live_network)
├── test_files/               hand-made CSVs for upload validation (not real traffic)
└── docs/
```

## Requirements

| | |
|---|---|
| OS | Windows 10/11 64-bit (primary target), Linux, macOS |
| Python | **3.11 or 3.12, 64-bit** (TensorFlow 2.16 has no 3.13 wheels; Keras 3.15 needs ≥ 3.11) |
| RAM | 4 GB to run; 16 GB recommended to train on the full dataset |
| Disk | ~3 GB (virtual environment) + ~1.2 GB for the dataset |
| Live capture (optional) | `requirements-live.txt`; on Windows Npcap + Administrator |
| GPU | not required |

## Quick start (Windows PowerShell)

### Run the pretrained model (no dataset needed)

```powershell
git clone https://github.com/<user>/DeepShield.git
cd DeepShield
powershell -ExecutionPolicy Bypass -File .\setup.ps1     # venv + packages + .env (first time: several minutes)
.\venv\Scripts\python.exe -m src.verify_model          # checks the trained model -> "MODEL READY"
powershell -ExecutionPolicy Bypass -File .\run.ps1       # web app on http://localhost:5000
```

Dashboard (second window): `.\venv\Scripts\streamlit.exe run dashboard.py` → http://localhost:8501.
If the model files were stored with Git LFS, run `git lfs install; git lfs pull` after cloning.

### Retrain (optional, needs the dataset)

```powershell
# put the CIC-IDS-2017 CSVs into datasets\CIC-IDS-2017\  (see "Dataset" below)
powershell -ExecutionPolicy Bypass -File .\train.ps1     # ends with TRAINING SUCCEEDED; replaces models\
```

Full step-by-step guide: [`docs/WINDOWS_SETUP_GUIDE.md`](docs/WINDOWS_SETUP_GUIDE.md).

macOS / Linux: `python3.11 -m venv venv && source venv/bin/activate && pip install -r requirements.txt && python -m src.verify_model && python app.py`.

## Dataset

Download `MachineLearningCSV.zip` from the
[CIC website](https://www.unb.ca/cic/datasets/ids-2017.html) and copy the 8
CSV files (or the extracted `MachineLearningCVE` folder) into
`datasets/CIC-IDS-2017/`. Sub-folders are fine; nothing needs merging or
renaming. The dataset is git-ignored. Details:
[`datasets/CIC-IDS-2017/README.md`](datasets/CIC-IDS-2017/README.md).

## Training and evaluation

```powershell
python -m src.train                          # full dataset
python -m src.train --max-rows-per-class 200000 --epochs 15   # faster run
python -m src.evaluate                       # re-evaluate on the same test split
python -m src.evaluate --csv labelled.csv    # evaluate on any labelled flow CSV
```

Training validates the data, prints progress and metrics, saves the best
model and all artifacts, writes `outputs/evaluation/evaluation_report.md`
(accuracy, macro/weighted F1, per-class report, confusion matrix,
FPR/FNR/detection rate, ROC-AUC/PR-AUC, per-label detection, weak classes,
latency, memory), and ends with `TRAINING SUCCEEDED` or `TRAINING FAILED`.
See [`docs/TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md).

## Trained model artifacts

`models/` holds the trained model; the five files always belong together:

| File | Contents |
|---|---|
| `model.keras` | trained LSTM (architecture + learned weights) |
| `model.weights.h5` | learned weights only (fallback for other Keras versions) |
| `preprocessing.json` | feature order, medians, clip bounds, log/standardisation — fitted on the training split |
| `model_manifest.json` | version, framework versions, classes, calibrated threshold, training config, dataset summary, test metrics, SHA-256 of every file |
| `consistency_probe.npz` | fixed inputs + expected outputs, re-checked at every start |

On every start the app (and `python -m src.verify_model`) checks presence,
Git LFS pointers, checksums, versions, shapes and reproduced predictions,
and shows a precise error otherwise — it never predicts with a broken or
untrained model. `.gitattributes` stores `models/**` byte-exact (no
line-ending conversion), which the checksums require. Git LFS is only
needed if a model file exceeds 50 MB. See
[`docs/MODEL_ARTIFACTS.md`](docs/MODEL_ARTIFACTS.md).

### Updating the saved weights after retraining

```powershell
powershell -ExecutionPolicy Bypass -File .\train.ps1                  # writes a new model version to models\
.\venv\Scripts\python.exe -m src.verify_model
powershell -ExecutionPolicy Bypass -File .\scripts\check_github_ready.ps1
git add models outputs
git commit -m "Retrained model <version>"
git push
```

Always commit all files of `models/` together. Full publishing guide:
[`docs/GITHUB_UPLOAD_GUIDE.md`](docs/GITHUB_UPLOAD_GUIDE.md).

## Using DeepShield

**Web UI** — http://localhost:5000: upload a flow CSV (CIC-IDS-2017 or
CICFlowMeter format). On the computer where the model was trained, real
held-out sample files are in `outputs/samples/` (not published — they are
dataset rows). The hand-made files in `test_files/` only have 13
columns and are rejected — they demonstrate validation errors.

**API**

| Endpoint | Description |
|---|---|
| `POST /predict` (form field `file`) | JSON result (see below); 400 bad file, 413 too large, 503 no usable model |
| `POST /analyze` | same, rendered as HTML |
| `GET /health` | `{"status": "ok", "model": "ready" | "not_trained" | "incomplete" | "corrupted" | "incompatible" | "inconsistent"}` |
| `GET /api/model/status` | model version, classes, threshold, test metrics — or the exact load error and how to fix it |
| `GET /api/cloud/health · history · statistics · analytics` | history/statistics (Firestore or local SQLite fallback) |

```powershell
curl.exe -F "file=@outputs\samples\heldout_DDoS.csv" http://localhost:5000/predict
```

Response fields: `predicted_class`, `confidence`, `risk_score`,
`should_alert`, `probabilities` (mean over flows), `window_summary`
(flows analysed, per-class counts, attack flows, most suspicious rows),
`csv_compatibility` (matched / missing / fuzzy-matched features, imputed
values, out-of-range fraction), `reliability` (`full`/`degraded`),
`warnings`, `labelled_evaluation` (if the file has labels), `model`
(version, threshold).

**Command line**: `python -m src.predict file.csv`.

**Live / pcap**: `python -m src.live --interface "Ethernet"`,
`--pcap capture.pcap`, or `--watch-dir <CICFlowMeter output>` — see
[`docs/REALTIME_DETECTION.md`](docs/REALTIME_DETECTION.md) (accuracy on
live traffic is not validated).

**Dashboard**: `streamlit run dashboard.py` → http://localhost:8501.

## How a prediction is made

1. Columns are mapped to the model's 77 features by name (CIC-IDS-2017,
   CICFlowMeter V4 and Python cicflowmeter spellings; fuzzy fallback).
   Files with < 90 % of the features are rejected; missing features or
   invalid values are filled with training medians and reported.
2. The saved preprocessing (clip, log, standardise) is applied.
3. Each flow is scored as the last element of a window of the 10 flows
   before it (first rows padded), exactly as in training.
4. A flow is an attack when P(attack) = 1 − P(Normal) ≥ the threshold
   calibrated on validation data (≤ 1 % benign false positives); its class
   is the most likely attack class.
5. File verdict: the most frequent attack class if ≥ 5 % of flows are
   attacks, else `Normal`. Risk score = 100 × mean attack probability of
   the most suspicious 5 % of flows. `should_alert` = risk score >
   `RISK_ALERT_THRESHOLD` (90).

## Configuration

Everything is optional and set in `.env` (copy of `.env.example`, which
documents every variable): server (`HOST`, `PORT`, `FLASK_DEBUG`,
`DEBUG_ERRORS`, `MAX_UPLOAD_MB`), paths (`DATA_DIR`, `MODEL_DIR`,
`OUTPUTS_DIR`, …), training hyper-parameters, upload/live thresholds,
alerts and Firestore. Relative paths are resolved against the project
folder.

## History, alerts, cloud, Docker

- **History**: `database/deepshield.db` (created automatically; older
  history files are migrated in place). Each record stores the model
  version, flows analysed and attack flows. Live detections are stored in
  their own table.
- **Alerts**: Email (SMTP 587/465), Telegram, Firebase — enabled in `.env`,
  sent on a background thread; tokens are never logged.
- **Firestore** (optional): set `FIRESTORE_ENABLED=true` and
  `FIRESTORE_CREDENTIALS_PATH`; `/api/cloud/*` falls back to SQLite.
- **Docker**: `Copy-Item .env.example .env; docker compose up --build`
  (API on 5000, dashboard on 8501; `models/`, `datasets/`, `outputs/`
  mounted as volumes). Not built in the audit environment.

## Tests

```powershell
pip install -r requirements-dev.txt          # (+ requirements-live.txt for live-capture tests)
pytest                                        # everything that can run without real data
pytest -m unit                                # fast unit tests
pytest -m "integration or smoke"              # app, artifacts, training runs
$env:DEEPSHIELD_REAL_DATA="1"; pytest -m real_dataset    # needs the real CSVs
$env:DEEPSHIELD_LIVE_TESTS="1"; pytest -m live_network   # real capture, admin/root
```

| Category | What it covers |
|---|---|
| unit | features/aliases, dataset validation, split, preprocessing, encoding, windows, metrics, db, alerts, config |
| integration | Flask routes, model status/503, artifact save/load/corruption/LFS/compatibility/consistency, inference, evaluation command, pcap → flows → model, dashboard |
| smoke | `python -m src.train` end-to-end, clean failures, resume after interruption |
| real_dataset | schema of your downloaded CSVs, trained model provenance (skipped without the data) |
| live_network | real packet capture on loopback (opt-in) |

Training/integration tests use a tiny model trained on **synthetic
CIC-shaped test data** (`tests/synthetic_cicids.py`). They verify code
paths only and say nothing about detection accuracy. Tests never touch the
real `models/`, `datasets/` or database.

## Troubleshooting

| Problem | Fix |
|---|---|
| "No trained model is available" | `git pull` / re-clone so `models/` has its 5 files, or train: `.\train.ps1` (needs the dataset) |
| "does not match the checksum" right after cloning on Linux/macOS | the model was committed without the `models/** -text` rule in `.gitattributes`; on the training computer: `git rm -r --cached models; git add models; git commit; git push` |
| "Trained model is incomplete" / "checksum" / "Git LFS pointers" | Restore all 5 files of `models/` from one training run (`git checkout -- models/`, `git lfs pull`) or retrain |
| "cannot be loaded with the installed TensorFlow/Keras" | Use Python 3.11/3.12 and `pip install -r requirements.txt` |
| "NO REAL CIC-IDS-2017 DATA FOUND" | Put the CSVs in `datasets/CIC-IDS-2017/` (sub-folders OK) |
| Training lists a file as `[BAD]` | Read the reason; remove/replace the file or use `--skip-invalid` |
| `MemoryError` while training | `--max-rows-per-class 200000`, close other programs |
| Training was interrupted | Run the same command again (resumes); `--fresh` to restart |
| Upload: "only N of the model's 77 flow features" | The CSV is not a CICFlowMeter flow export |
| "outside the range seen in training" warning | Traffic differs from CIC-IDS-2017 — treat predictions with caution |
| `python -m src.live`: "needs the optional live-capture packages" | `.\setup.ps1 -Live`; on Windows install Npcap, run as Administrator |
| `No matching distribution found for tensorflow` | Python 3.13+ or 32-bit Python — install 64-bit Python 3.11 |
| Scripts blocked | `powershell -ExecutionPolicy Bypass -File .\run.ps1` |
| Port 5000 busy | `PORT=5001` in `.env` |
| `curl` behaves oddly in PowerShell | use `curl.exe` |

## Known limitations

- The reported metrics come from one training run on a held-out part of
  CIC-IDS-2017 (see `outputs/evaluation/evaluation_report.md`); they are
  not a guarantee for other networks.
- CIC-IDS-2017 is a 2017 lab capture; high test scores do not transfer
  automatically to other networks. Check weak classes, the "unseen
  flows" metrics and the false-positive rate in the report.
- Live detection uses the Python re-implementation of CICFlowMeter;
  some features differ from the Java tool that produced the dataset, and
  live accuracy has not been validated (drift warnings are shown).
- Very rare attack types (Infiltration 36 rows, Heartbleed 11, SQL
  injection 21) cannot be learned reliably; they are grouped into
  `Other` / `Web Attack`.
- The model uses `Destination Port` as a feature (as the original
  project did); this can act as a shortcut on the lab data. Remove it
  with `EXCLUDED_FEATURES=Fwd Header Length.1,Destination Port` and retrain
  to compare.
- No user authentication; Flask development server. Use a WSGI server and
  an authenticating proxy before exposing it to a network.

## Security notes

- Debug mode and error details are off by default; the server listens on
  127.0.0.1 unless `HOST` is changed.
- Uploads: `.csv` only, 25 MB limit, private temporary folder, deleted after
  analysis.
- Trained preprocessing is JSON (no pickles). `model.keras` should still
  only be loaded from sources you trust.
- Secrets only in `.env` / `credentials/` (git- and docker-ignored).
- No `LICENSE` file yet — choose one before publishing.

## Dataset citation

Iman Sharafaldin, Arash Habibi Lashkari, Ali A. Ghorbani, *"Toward
Generating a New Intrusion Detection Dataset and Intrusion Traffic
Characterization"*, ICISSP 2018. Canadian Institute for Cybersecurity,
University of New Brunswick — https://www.unb.ca/cic/datasets/ids-2017.html
