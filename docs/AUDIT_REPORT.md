# DeepShield — Technical Audit Report

> **Superseded in part.** This is the first audit (phase 1). The
> training-ready version changed the model, dataset location (`datasets/CIC-IDS-2017/`),
> artifacts and tests (the old shipped model was removed, `data/` replaced).
> See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) for the current state.

**Date:** 16 October 2026  
**Scope:** the complete project as received in `DeepShield_Fixed.zip`
(folder `DeepShield_FixedForRealDataset/`, 72 files) — all source code,
configuration, dependencies, model artifacts, templates, tests, Docker
files, scripts and documentation.  
**Result:** 34 problems fixed (33 confirmed by reproduction or inspection, 1 defensive); the automated suite went from
**56 passed / 1 failed** (57 tests, and the run corrupted a model file) to
**130 passed / 0 failed** on Python 3.11 and 3.12 with the real libraries.

---

## 1. How the audit was done

| Item | Detail |
|---|---|
| Environment | Linux x86-64 container, 2 CPUs, 7.7 GB RAM, no GPU |
| Python | 3.11.17 and 3.12.3 (separate clean virtual environments) |
| Libraries (real, not stubbed) | TensorFlow 2.16.2, Keras 3.15.1, scikit-learn 1.8.0, NumPy 1.26.4, pandas 2.3.3, Flask 3.1.3, Streamlit 1.60.0, firebase-admin 7.7.0, google-cloud-firestore 2.27.0 |
| Tools | pytest, Playwright/Chromium (real browser UI tests), PowerShell 7.4 (run.ps1), aiosmtpd (local SMTP server with STARTTLS+AUTH), pyflakes, `docker compose config` |
| Method | Read every file → reproduce each suspected problem with a script or test against the **original** code → fix → add a regression test → re-run everything; final check from a fresh ZIP extract → `git commit` → push → clone → new venv → full suite + live server |

**Could not be accessed from the audit environment:** the CIC-IDS-2017
download server (HTTP 403 through the network proxy), Hugging Face /
Kaggle mirrors, a live Google Cloud Firestore project, the Telegram API,
a Docker daemon, and a Windows machine. Everything depending on these is
marked **NOT VERIFIED** below.

### Architecture (as found, unchanged)

`app.py` (Flask: web UI `/`, `/analyze`; JSON `/predict`, `/health`;
blueprint `/api/cloud/*`) → `src/pipeline.py` inference path
(`cleaning` → `encoding` column matching → `scaling` clip+MinMax →
`sequence_builder` windows) → Keras LSTM `models/model.keras` →
`src/predict.py` risk score → SQLite history (`src/db.py`), alerts
(`src/alerts.py`), Firestore (`src/cloud/`, Null-object fallback).
`dashboard.py` (Streamlit) reads SQLite and `outputs/`. Training:
`src/train.py` over `data/*.csv`.

---

## 2. Problems found, root causes and fixes

Severity: **C** critical, **H** high, **M** medium, **L** low.

### 2.1 Correctness / functionality

| # | Sev | Problem (confirmed how) | Root cause | Fix | Files |
|---|---|---|---|---|---|
| 1 | C | **Running the tests overwrote the real model file** `models/feature_clip_bounds.joblib` with `{'a': (0.1, 9.9)}` (hash before/after the original suite differed), silently disabling outlier clipping for every later prediction. The same test also failed. | `scaling_pipeline()` saves clip bounds to `config.FEATURE_CLIP_BOUNDS_PATH`; the test only redirected `SCALER_PATH`, and its assertion predated clipping. | Test redirects both artifacts and asserts the clipping semantics; new autouse guard in `conftest.py` fails any test that changes a file in `models/`. | `tests/test_scaling.py`, `tests/conftest.py` |
| 2 | C | **Firestore upload never worked with the real SDK.** Reproduced with the real `google-cloud-firestore` client: every upload raised `ReadAfterWriteError`, `save_prediction()` returned `False`, aggregates/daily stats were never written, and **4 duplicate prediction documents** were created per prediction. | The transaction wrote `aggregates/summary` before reading `daily_stats/{date}` (Firestore requires all reads first); the document id was generated inside the retried function. The earlier V&V used a fake SDK that didn't enforce the rule. | Read both documents, then write; generate the document reference once outside the retry so retries overwrite the same document. | `src/cloud/firestore_service.py`, new `tests/test_firestore_service_sdk.py` |
| 3 | H | **Predictions ignored everything except the last 10 rows** of an uploaded file. Prepending 20 DDoS rows to 10 normal rows gave *identical* probabilities, while `rows_used` reported 30. | `build_single_sequence_for_inference()` kept only `X[-10:]`. | One 10-row window per row (first rows padded as before), batch-scored; verdict = highest **average** probability; new `window_summary` (per-class counts) in the JSON and on the result page; `rows_used` now true. | `src/sequence_builder.py`, `src/pipeline.py`, `src/predict.py`, `templates/result.html`, `static/style.css` |
| 4 | H | **Shipped model cannot load on Python 3.10**, which the docs listed as supported; scikit-learn drift. | `model.keras` was saved with Keras 3.15.1 (requires Python ≥ 3.11); `keras` was unpinned; `scikit-learn>=1.3` installed 1.9.1 while the `.joblib` files were pickled with 1.8.0 (`InconsistentVersionWarning`). | Pinned `keras>=3.15.1,<3.16`, `scikit-learn>=1.8.0,<1.9`; documented Python 3.11/3.12; `run.ps1` checks the version. | `requirements.txt`, docs, `run.ps1` |
| 5 | H | **`pip install -r requirements.txt` took >10 minutes** of resolver backtracking (first attempt had installed nothing after 10 min). | TensorFlow 2.16 needs `protobuf<5`; newest Google Cloud libraries need protobuf ≥ 5, so pip walked back through dozens of versions. | Bounded `protobuf`, `grpcio-status`, `streamlit`; moved pytest to `requirements-dev.txt`; removed unused `pytest-flask`. Clean, cache-free install now **115 s (Py 3.11) / 87 s (Py 3.12)**. | `requirements.txt`, `requirements-dev.txt` |
| 6 | M | **`logs/app.log` was never created; `LOG_LEVEL` ignored.** | `cleaning.py`, `pipeline.py`, `predict.py`, `train.py` called `logging.basicConfig()` at import; `setup_logging()` returned early when the root logger already had a handler. | Removed library `basicConfig` calls; `setup_logging()` honours `LOG_LEVEL`, is idempotent via a handler marker; CLI entry points call it. | `src/logging_config.py`, `src/cleaning.py`, `src/pipeline.py`, `src/predict.py`, `src/train.py` |
| 7 | M | **Starting the app from another folder broke it** when `.env` contained the relative paths from `.env.example`: model "not found", database created in the wrong folder. | Relative env paths were resolved against the current directory; `load_dotenv()` used a call-stack search. | `_env_path()` resolves relative paths against the project root; `.env` loaded explicitly from the project root; `DATA_DIR`/`OUTPUTS_DIR` configurable. | `src/config.py`, `src/cleaning.py` |
| 8 | M | **Semicolon- and tab-separated CSVs were read as one column** (then rejected as "missing almost all data"); Windows-1252 files were rejected; binary files gave a parser error. | pandas `sep=None` sniffing failed on these headers and silently fell back to commas; UTF-8 only. | Explicit delimiter detection (`,` `;` tab `|`), UTF-8/BOM → Windows-1252 fallback, binary detection with a clear message. | `src/cleaning.py` |
| 9 | M | **Result page contradicted itself** (confirmed in the browser with the original code): `test_04` showed the badge "Suspicious activity detected: Other" together with "No significant risk indicators were found". | Template only had alert / no-alert branches. | Third, yellow "possible attack — review recommended" banner. | `templates/result.html`, `static/style.css` |
| 10 | M | **Upload box rendered broken** (dashed box collapsed into a sliver overlapping the text) — seen in Chromium screenshots. | `.dropzone` is a `<label>` (inline) containing block elements. | `display: block`; spacing under error messages. | `static/style.css` |
| 11 | M | **`docker compose` broke when `PORT` ≠ 5000** in `.env`. | `env_file` passed `PORT` into the container, so the app listened on that port while the mapping and health check targeted 5000. | Compose sets `HOST=0.0.0.0`, `PORT=5000` for the container; `.env` `PORT` only changes the host port. | `docker-compose.yml`, `Dockerfile` |
| 12 | M | **Model-version errors were reported as a bad upload (HTTP 400).** | Keras load errors are `ValueError`/`TypeError`, caught by the generic `ValueError` branch. | `ModelLoadError` → HTTP 500 with clear fix instructions; thread-safe lazy model load; label encoder cached; Keras progress bars removed from server logs. | `src/predict.py`, `app.py` |
| 13 | M | **Training evaluation could crash** if a class was absent from the test split (confirmed: scikit-learn raises *"Number of classes, 5, does not match size of target_names, 6"*). | `classification_report(target_names=6 names)` without `labels=`. | `labels=` for the report and a fixed 6×6 confusion matrix. | `src/train.py` |
| 14 | M | **Misconfigured Firestore reported as `"disabled"`** (docs/demo promised `"unavailable"`). | Factory fell back to the Null service with the default status. | Null service carries a status; factory uses `"unavailable"` with the reason. | `src/cloud/null_service.py`, `src/cloud/factory.py` |
| 15 | L | Dashboard used Streamlit's `use_container_width`, flagged by Streamlit as removed after 2025-12-31 (deprecation warnings now, breakage later); KPI "Total Alerts Sent" counted triggered, not sent, alerts. | API drift; wording. | `width="stretch"`; label "High-Risk Alerts Triggered"; `streamlit>=1.50,<1.61`. | `dashboard.py`, `requirements.txt` |
| 16 | L | *Defensive, not reproduced in headless Chromium:* browsers that restore pages from the back/forward cache (e.g. Firefox, Safari) can show the upload page with the loading overlay still up and the button disabled after *Back*. | Submit handler state is restored by bfcache. | `pageshow` handler resets it. | `templates/index.html` |
| 17 | L | Inconsistent API error JSON (some 400s lacked `"success": false`); 413 returned an HTML page from the JSON API. | Ad-hoc responses; no 413 handler. | Uniform error shape; JSON 413 for `/predict`, form error for `/analyze`; `/analyze` validation errors now 400. | `app.py` |
| 18 | L | Port 465 (SMTPS) e-mail servers failed. | `starttls()` always called. | `SMTP_SSL` on 465, STARTTLS otherwise. | `src/alerts.py` |
| 19 | L | `download_dataset.py` crashed with `EOFError` when run non-interactively, left truncated zips on failure, ignored `DATA_DIR`. | — | `--yes` flag, EOF handling, cleanup, uses `config.DATA_DIR`. | `download_dataset.py` |
| 20 | L | `run.ps1` gave cryptic errors on Python 3.13, depended on `Activate.ps1` (execution policy), and started the app even if install/training failed. | No checks. | Finds Python 3.11/3.12 (64-bit), uses the venv's `python.exe` directly, checks exit codes, creates `.env`. | `run.ps1` |
| 21 | L | Missing `data/` folder (referenced by docs, compose, Dockerfile); `models/README_EMPTY_BY_DESIGN.txt` and `outputs/README_EMPTY_BY_DESIGN.txt` claimed the folders were empty although a model and report are shipped. | Packaging. | Added `data/README.md` (+ `.gitkeep`), `models/README.md` (artifact list, provenance, versions), `outputs/README.md`. | — |
| 22 | L | Documentation errors: `python -m src.app` (doesn't exist), `src/app.py`, `model.h5`, one-hot `Protocol`, "Python 3.10 works", "model is trained on first run", alert rule `>=` vs code `>`, demo used a file the model classifies as Normal. | Docs not updated with code. | Rewrote `README.md`, `docs/RUNNING_INSTRUCTIONS.md`; corrected `DEMO_GUIDE.md`, `test_files/README_TEST_FILES.md`; audit notes added to `VV_REPORT.md`, `BUGFIX_REPORT.md`, `ARCHITECTURE.md`. | docs |

### 2.2 Security

| # | Sev | Problem | Fix |
|---|---|---|---|
| 23 | C | `app.run(host="0.0.0.0", debug=True)` exposed the **Werkzeug interactive debugger (remote code execution)** to the whole network — also inside Docker. Confirmed live: the original prints `Debug mode: on` and `Running on all addresses (0.0.0.0)`. | `FLASK_DEBUG` (default `false`), `HOST` (default `127.0.0.1`; Docker sets `0.0.0.0` with debug off); warning if debug is enabled on a non-local interface. |
| 24 | H | `DEBUG_ERRORS = True` hard-coded: 500 responses leaked exception types/messages. | `DEBUG_ERRORS` env setting, default `false` (tested: internal message no longer in the response). |
| 25 | H | No `.dockerignore`: `docker build` copied `.env`, `credentials/` (service-account keys), `data/` (~1 GB) and `venv/` into the image. | Added `.dockerignore`. |
| 26 | H | **Telegram bot token written to `logs/app.log`** on network errors (observed live: the URL `/bot<token>/sendMessage` appeared in the error line). | Token redacted from all Telegram log messages (tested). |
| 27 | M | `.gitignore` missed `venv/`, `data/` CSVs, zips, more key-file patterns, generated plots → `git add .` would stage ~1 GB of data and the venv. | Rewrote `.gitignore`; added `.gitattributes`; verified with simulated secrets/data that nothing sensitive is staged. |
| 28 | M | `.env` shipped inside the ZIP (placeholder values only, no real secrets). | Removed; `.env.example` documents every variable. |
| 29 | M | Static fallback `SECRET_KEY="dev-secret-key-change-me"`. | Random per-process key when unset. |
| 30 | M | Upload handling: client filename used in the temp path; temp folder leaked if saving failed. | Fixed internal name `upload.csv`, `shutil.rmtree` in `finally` (tested). |
| 31 | L | `/api/cloud/history?limit=-1` returned the whole table (SQLite `LIMIT -1`). | `limit` clamped to 1–500, `days` to 1–90 (tested). |

### 2.3 Performance / resource usage

| # | Problem | Fix | Measured |
|---|---|---|---|
| 32 | Training windowing built a Python list of float64 slices then copied them (documented out-of-memory in `BUGFIX_REPORT.md`). | `sliding_window_view` + one float32 materialisation (identical windows, verified against the original algorithm). | Preprocessing peak RSS on CIC-IDS-2017-shaped data (700,000 rows × 79 columns, random values): **2.83 GB → 2.35 GB (−17 %)**, 21.8 s → 20.5 s. Full dataset (~2.8 M rows) extrapolates to ≈ 9 GB for preprocessing → 16 GB RAM recommended. |
| 33 | Label counting copied the full 79-column frame; the raw frame stayed alive during cleaning and training. | Count on the label column only; release references early. | (included above) |
| 34 | Alerts (SMTP/Telegram/FCM, 10 s timeouts each) ran inside the HTTP request. | Dispatched on a background thread like the Firestore upload. | Live: request returned in 0.75 s (incl. first model load) while the e-mail was delivered in the background. |

Additional measurements (Python 3.11, 2 CPUs): scoring a 25 MB upload
(76,000 rows, every row scored) takes **3.4 s**, peak process memory
**≈ 0.86 GB**; 20 concurrent `/predict` requests (10 in parallel)
completed in 2.9 s, all HTTP 200, 20 history rows written.

### 2.4 Added (opt-in) to make the shipped model reproducible

`python -m src.train --max-rows-per-class N` caps each target class at N
rows (all minority rows kept) — the kind of stratified subsample the
author used for the shipped model but which was not in the code. Default
training (no flag) is unchanged. `TRAIN_EPOCHS` can be set in `.env`.

---

## 3. Test results

### 3.1 Automated tests — final run in a fresh clone (Python 3.11.17)

| Test module | Tests | Result |
|---|---|---|
| `test_api.py` — routes, security defaults, errors, 413, temp-file cleanup, all 11 bundled files end-to-end, async alerts | 28 | PASS |
| `test_cleaning.py` — cleaning, delimiter/encoding/binary/empty detection, dataset loader | 22 | PASS |
| `test_encoding.py` — label mapping, column matching, fuzzy matching, defaults | 11 | PASS |
| `test_scaling.py` — clipping, scaler fit-on-train-only (no longer touches `models/`) | 5 | PASS |
| `test_sequence_builder.py` — equivalence with the original windowing, inference windows | 7 | PASS |
| `test_predict.py` — real model: every row scored, regression for the last-10-rows bug, model-load error | 9 | PASS |
| `test_db.py` — SQLite history | 8 | PASS |
| `test_alerts.py` — e-mail (587/465), Telegram, failure isolation, token redaction | 7 | PASS |
| `test_cloud_service.py` — Null service, retry, factory (`disabled` / `unavailable`) | 10 | PASS |
| `test_cloud_api.py` — `/api/cloud/*` fallback, filters, bounded params | 10 | PASS |
| `test_firestore_service_sdk.py` — real Firestore client, fake network layer | 4 | PASS |
| `test_config_and_logging.py` — path resolution, secure defaults, log file | 7 | PASS |
| `test_training_smoke.py` — `src.train` → artifacts → `src.predict` on throwaway generated data (code path only) | 2 | PASS |
| **Total** | **130** | **130 PASS, 0 FAIL** (43.9 s) — also **130 PASS on Python 3.12.3** |

Regression proof: the new Firestore tests **fail against the original
`firestore_service.py`** (`ReadAfterWriteError`, 4 duplicate documents)
and pass after the fix. After the full run, every file in `models/` is
byte-identical and `git status` is clean.

### 3.2 Manual / system tests

| Test | Result |
|---|---|
| Clean install from `requirements-dev.txt`, no pip cache — Python 3.11 / 3.12 | PASS (115 s / 87 s) |
| ZIP → `git init/add/commit` → push → clone → new venv → install → full suite | PASS (86 tracked files, 0.8 MB) |
| `python app.py` startup: debug off, bound to 127.0.0.1, DB + `logs/app.log` created | PASS |
| Shutdown with Ctrl+C (SIGINT) and SIGTERM, no traceback | PASS |
| Started from a different working directory with relative `.env` paths | PASS |
| All endpoints with curl: `/`, `/health`, `/predict` (8 valid → 200, 3 invalid → 400), no file → 400, 30 MB → 413 JSON, `/analyze`, `/api/cloud/*`, 404, 405 | PASS |
| Browser UI (Chromium/Playwright): upload, result page, warning banner, Back button, "Analyze another", invalid-file and missing-column errors, empty submit, mobile width | PASS (12/12) |
| Streamlit dashboard: live run, KPIs, charts, no exceptions or deprecation messages | PASS |
| E-mail alert end-to-end to a local SMTP server with STARTTLS + AUTH | PASS (mail received) |
| Telegram failure is logged without the token and doesn't affect the response | PASS |
| `run.ps1` on PowerShell 7.4 (Linux): unsupported Python → clear error, exit 1; supported Python → install, `.env`, app serves `/predict` | PASS |
| `download_dataset.py` with blocked network → clear instructions, no partial file | PASS |
| `docker compose config` | PASS (syntax only) |
| pyflakes over all Python files | PASS (0 warnings) |

### 3.3 Not verified

| Item | Why |
|---|---|
| **Model accuracy on real CIC-IDS-2017 data** (the reported 0.870 accuracy in `outputs/metrics_report.txt`) | Dataset download blocked. The metrics come from the author's run and are not re-verified. |
| Training on the real dataset (full or capped) | Same. The training *code path* is verified end-to-end on generated data only. |
| Detection quality on the bundled `test_files/` | They are hand-made, not real traffic: 1 of 6 labelled files is predicted as its intended class (normal → Normal; DDoS/PortScan/Web → Normal; Brute Force/single-row DDoS → Other). Same pattern as the original code. |
| Live Google Cloud Firestore (credentials, composite indexes, network) | No project/credentials; verified with the real client library and a fake network layer only. |
| Telegram and Firebase Cloud Messaging delivery | No network access to those services. |
| `docker build` / `docker compose up` | No Docker daemon. |
| Windows 10/11 and Windows PowerShell 5.1 | No Windows machine; `run.ps1` verified on PowerShell 7.4 (Linux) with Windows-style paths. |

---

## 4. Remaining limitations (documented, not changed)

1. **Training windows are built after a shuffled split**, so a training
   "sequence" is 10 randomly ordered flows, not 10 consecutive flows as the
   old README claimed; the LSTM mostly learns from each window's last flow.
   Changing this needs retraining and validation on the real dataset.
2. **Model quality** is unverified (see 3.3); `Normal` recall in the
   author's report is only 0.62, so false alarms on normal traffic are
   expected.
3. **No authentication/authorisation** on any endpoint, no CSRF token on
   the upload form, and the Flask development server is used — fine on a
   trusted machine; use a WSGI server and an authenticating proxy if
   exposed.
4. Firestore filtered history queries need composite indexes (falls back
   to SQLite until they exist).
5. If `FIREBASE_CREDENTIALS_PATH` and `FIRESTORE_CREDENTIALS_PATH` point to
   different keys, whichever feature initialises Firebase first wins.
6. A Firestore retry after a lost commit acknowledgement could count one
   prediction twice in the aggregate counters (rare edge case).
7. `.joblib` artifacts are pickles: only load trusted files.
8. Loading + cleaning the full dataset needs ≈ 9 GB RAM (extrapolated);
   `--max-rows-per-class` shrinks only the training stage.

---

## 5. Files

**Modified:** `app.py`, `dashboard.py`, `download_dataset.py`, `run.ps1`,
`requirements.txt`, `Dockerfile`, `docker-compose.yml`, `.env.example`,
`.gitignore`, `README.md`, `src/config.py`, `src/cleaning.py`,
`src/pipeline.py`, `src/predict.py`, `src/sequence_builder.py`,
`src/train.py`, `src/logging_config.py`, `src/alerts.py`,
`src/cloud_api.py`, `src/cloud/firestore_service.py`,
`src/cloud/null_service.py`, `src/cloud/factory.py`,
`templates/index.html`, `templates/result.html`, `static/style.css`,
`tests/conftest.py`, `tests/test_api.py`, `tests/test_cleaning.py`,
`tests/test_cloud_api.py`, `tests/test_cloud_service.py`,
`tests/test_encoding.py`, `tests/test_predict.py`, `tests/test_scaling.py`,
`docs/RUNNING_INSTRUCTIONS.md`, `docs/DEMO_GUIDE.md`, `docs/VV_REPORT.md`,
`docs/BUGFIX_REPORT.md`, `docs/ARCHITECTURE.md`,
`test_files/README_TEST_FILES.md`.

**Added:** `.dockerignore`, `.gitattributes`, `pytest.ini`,
`requirements-dev.txt`, `data/README.md`, `data/.gitkeep`,
`logs/.gitkeep`, `models/README.md`, `outputs/README.md`,
`docs/AUDIT_REPORT.md`, `docs/WINDOWS_SETUP_GUIDE.md`,
`docs/GITHUB_UPLOAD_GUIDE.md`, `tests/test_alerts.py`,
`tests/test_config_and_logging.py`, `tests/test_firestore_service_sdk.py`,
`tests/test_sequence_builder.py`, `tests/test_training_smoke.py`.

**Removed:** `.env` (local settings file), `models/README_EMPTY_BY_DESIGN.txt`,
`outputs/README_EMPTY_BY_DESIGN.txt` (replaced by accurate READMEs).

**Unchanged:** `src/model.py`, `src/encoding.py`, `src/scaling.py`,
`src/db.py`, `src/cloud/interfaces.py`, `src/cloud/retry.py`,
`src/cloud/__init__.py`, all model artifacts in `models/`,
`outputs/metrics_report.txt`, all `test_files/*.csv`,
`docs/SCOPE_LOCK.md`, `docs/FINAL_REFLECTION.md`, the model architecture,
hyper-parameters, feature list, label mapping and UI design.

---

## 6. Final readiness checklist

### VERIFIED AND WORKING
- [x] App start/stop, web UI, JSON API, health check, dashboard
- [x] Shipped model loads and predicts (Keras 3.15.1, scikit-learn 1.8.0, no warnings)
- [x] Upload validation and clear errors for empty, non-CSV, too-large and column-less files
- [x] SQLite history, `/api/cloud/*` local fallback, statistics, analytics
- [x] E-mail alerts (local SMTP with STARTTLS + AUTH)
- [x] Clean install on Python 3.11 and 3.12; 130/130 tests on both
- [x] Clone-from-Git workflow: install → test → run
- [x] No secrets, datasets, databases, logs or venvs tracked; no file > 1 MB; Git LFS not needed

### FIXED AND TESTED
- [x] Test suite no longer corrupts `models/` (guarded)
- [x] Firestore transaction order + duplicate documents (real client library)
- [x] Whole-file inference (every row scored) + accurate `rows_used`
- [x] Debug server / error-detail exposure, `.dockerignore`, token redaction, temp files, bounded params
- [x] Logging to `logs/app.log`, `LOG_LEVEL`
- [x] Path resolution from any working directory
- [x] Semicolon/tab/Windows-1252/BOM CSVs
- [x] Result banner logic, upload box CSS, Back-button state
- [x] Dependency pins (Keras / scikit-learn / protobuf) and install time
- [x] Training windowing memory, evaluation robustness, `--max-rows-per-class`
- [x] Background alerts, SMTPS port 465, `run.ps1`, `download_dataset.py`

### NOT VERIFIED
- [ ] Model accuracy / training on the real CIC-IDS-2017 dataset
- [ ] Live Firestore, Telegram, Firebase Cloud Messaging
- [ ] Docker image build and containers
- [ ] Native Windows / Windows PowerShell 5.1

### REQUIRES USER ACTION
- [ ] Use Python 3.11 or 3.12 (64-bit)
- [ ] Download CIC-IDS-2017 into `data/` to re-train or to measure real accuracy (recommended before relying on the model)
- [ ] For cloud/alerts: create `.env` from `.env.example` and add your own credentials (keep `credentials/` and `.env` private)
- [ ] For Firestore filtered history: create the composite indexes Firestore asks for (link appears in `logs/app.log`)
- [ ] Choose and add a `LICENSE` before publishing
- [ ] Test `run.ps1` / Docker once on your own Windows machine
- [ ] Add authentication / a production WSGI server before exposing the app beyond a trusted network
