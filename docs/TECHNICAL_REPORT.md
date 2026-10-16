# DeepShield — Technical Report (training-ready version)

**Date:** 16 October 2026
**Input:** `DeepShield_GitHubReady.zip` (the phase-1 audited version, 130 tests passing)
**Output:** `DeepShield_AI_Training_Ready.zip`
**Goal:** train once on the real CIC-IDS-2017 data on your computer, save every trained
artifact, publish code + trained model (without the dataset) to GitHub, and let anyone
who clones it run the trained model without the dataset and without retraining.

> ### Read this first — what is and is not proven
>
> - **No real training was executed.** The CIC-IDS-2017 dataset was not available in
>   the build environment (and was not downloaded or generated, as required). The
>   package therefore contains **no trained model and no accuracy figures**.
> - **The previously shipped model was removed.** It used 13 features, had no
>   recorded provenance and is incompatible with the corrected pipeline (§1, §3).
>   **Until you run `.\train.ps1` once, DeepShield makes no predictions**: it starts,
>   says "No trained model is available" and returns HTTP 503 for predictions. This is
>   deliberate — the project never falls back to an untrained or mismatched model.
> - Everything else (data loading/validation, split, preprocessing, training, resume,
>   saving, loading on another machine, corruption detection, evaluation, the web app,
>   pcap and loopback live capture) was **executed and tested** — using a synthetic
>   CIC-shaped test generator that exists only under `tests/`. Those runs prove the
>   code paths work; they say nothing about detection accuracy.

---

## 1. Problems discovered

| # | Problem | Effect |
|---|---|---|
| 1 | Training windows (10 flows) were built **after shuffling rows**, so a "sequence" was 10 unrelated flows; the shuffled split also put overlapping windows into train and test | The LSTM learned no temporal structure; test scores were inflated by leakage |
| 2 | Only **13 of 78** CIC-IDS-2017 features were used | Most attack signatures (flags, IAT, active/idle, bulk, header stats) unavailable |
| 3 | All four DoS variants were merged into DDoS and Bot was grouped into `Other` (6 classes) | Two different attack families could not be told apart; Bot not reported |
| 4 | Scaler, clip bounds and medians fitted on the **full** dataset before splitting | Preprocessing leakage |
| 5 | No class-imbalance handling (BENIGN ≈ 80 %) | Rare attacks predicted as Normal |
| 6 | Decision = argmax with no calibrated threshold | Uncontrolled false-positive / miss trade-off |
| 7 | Uploads with missing columns were silently filled with medians and still "predicted" | Hand-made `test_files` produced confident nonsense (e.g. "DDoS" file → Normal) |
| 8 | Hand-made test files were far outside the training range (e.g. thousands of packets where 99 % of training flows have ≤ 33) | Values clipped → attack pattern lost |
| 9 | **No live capture existed** (only CSV upload), although real-time detection was described | Feature claimed but absent |
| 10 | Shipped model: no manifest, no dataset/split record, no checksums; pickled `.joblib` preprocessing tied to one scikit-learn version | Unverifiable provenance; breaks on other machines |
| 11 | Loader fell back to whatever files were present; no check that model and preprocessing belonged together | Silent mismatches possible |
| 12 | Dataset expected flat in `data/`; one bad CSV aborted loading with a pandas traceback; Windows-1252 bytes in the Thursday file caused `UnicodeDecodeError` | Fragile setup on Windows |
| 13 | Training materialised every window as one dense array (each flow copied 10×) | Memory grows ~10× with the dataset; impractical for the full dataset on a laptop |
| 14 | No checkpoints/resume; an interruption lost all progress | |
| 15 | Third-party `cicflowmeter 0.2.0` + scapy ≥ 2.6 produce **0 flows** (packet hook never called) and emit flows only after 240 s idle; its BPF filter needs libpcap | Found while building live mode; worked around in `src/live.py` |

## 2. Root causes of poor detection (established)

Established by code inspection and by running the old pipeline on its own test files: problems 1, 2, 4,
7 and 8 above. The dominant causes were (a) shuffled "sequences" plus window
leakage — training measured memorisation, not detection; (b) 13 features; (c)
uploads that lacked most features being accepted and median-filled; (d) demo files
whose values lie far outside CIC-IDS-2017 ranges. Whether the corrected model
detects well on **your** data can only be established by your training run
(`outputs/evaluation/evaluation_report.md`).

## 3. Existing AI models and training status

| Model | Status |
|---|---|
| Previous `models/model.keras` + 5 `.joblib` files | **Removed from the package.** 13-feature input, incompatible with the new pipeline, provenance unknown, its reported 0.870 accuracy not reproducible. |
| New LSTM (`src/model.py`) | Implemented, trained and verified end-to-end **only on synthetic test data**. **Not trained on CIC-IDS-2017.** `models/` contains only `README.md`. |

No weights were invented and none are shipped.

## 4. Files created, modified, removed (relative to `DeepShield_GitHubReady.zip`)

**Created**
- Code: `src/features.py`, `src/dataset.py`, `src/splitting.py`, `src/artifacts.py`,
  `src/evaluate.py`, `src/live.py`.
- Scripts: `setup.ps1`, `train.ps1`, `scripts/enable_git_lfs.ps1`, `requirements-live.txt`.
- Dataset folder: `datasets/CIC-IDS-2017/README.md`, `datasets/CIC-IDS-2017/.gitkeep`.
- Documentation: `docs/TRAINING_GUIDE.md`, `docs/MODEL_ARTIFACTS.md`,
  `docs/REALTIME_DETECTION.md`, `docs/TECHNICAL_REPORT.md`.
- Tests: `tests/synthetic_cicids.py` (test-only generator), `test_features.py`,
  `test_dataset.py`, `test_splitting.py`, `test_artifacts.py`, `test_inference.py`,
  `test_training.py`, `test_evaluate.py`, `test_live.py`, `test_dashboard.py`,
  `test_real_dataset.py`, `test_repository_layout.py`.

**Modified**
- Core: `src/config.py`, `src/cleaning.py`, `src/encoding.py`, `src/scaling.py`,
  `src/sequence_builder.py`, `src/model.py`, `src/pipeline.py`, `src/train.py`,
  `src/predict.py`, `src/db.py`.
- App: `app.py`, `dashboard.py`, `templates/index.html`, `templates/result.html`,
  `static/style.css`.
- Setup: `run.ps1`, `download_dataset.py`, `requirements.txt`, `pytest.ini`,
  `.env.example`, `.gitignore`, `.gitattributes`, `.dockerignore`, `Dockerfile`,
  `docker-compose.yml`.
- Documentation: `README.md`, `models/README.md`, `outputs/README.md`,
  `test_files/README_TEST_FILES.md`, and `docs/` WINDOWS_SETUP_GUIDE, GITHUB_UPLOAD_GUIDE,
  RUNNING_INSTRUCTIONS, DEMO_GUIDE, ARCHITECTURE (update note), AUDIT_REPORT (update note).
- Tests: `conftest.py`, `test_api.py`, `test_cleaning.py`, `test_config_and_logging.py`,
  `test_db.py`, `test_encoding.py`, `test_scaling.py`, `test_sequence_builder.py`; markers
  added in `test_alerts.py`, `test_cloud_api.py`, `test_cloud_service.py`,
  `test_firestore_service_sdk.py`.

**Removed**
- `models/model.keras`, `models/scaler.joblib`, `models/label_encoder.joblib`,
  `models/feature_columns.joblib`, `models/feature_clip_bounds.joblib`,
  `models/feature_defaults.joblib` (old model, see §3).
- `outputs/metrics_report.txt` (metrics of the old model; regenerated by training).
- `data/README.md`, `data/.gitkeep` (replaced by `datasets/CIC-IDS-2017/`).
- `tests/test_predict.py`, `tests/test_training_smoke.py` (replaced by
  `test_inference.py` / `test_training.py`).
- Functions `cleaning.load_all_csvs_from_folder` / `clean_pipeline_from_folder`
  (replaced by `src/dataset.py`).

Kept unchanged in behaviour: web upload UI, JSON API, `/api/cloud/*`, Firestore
integration, Email/Telegram/Firebase alerts, SQLite history (migrated in place),
Streamlit dashboard, Docker setup.

## 5. Dataset directory structure

```
datasets/
└── CIC-IDS-2017/
    ├── README.md        (what to download, expected files, how to verify)
    ├── .gitkeep
    └── <your CSVs>      (git-ignored; flat or in sub-folders, e.g. MachineLearningCVE/*.csv)
```

Override with `DATA_DIR=` in `.env` or `--data-dir`. Expected files: the 8
`*.pcap_ISCX.csv` files of `MachineLearningCSV.zip` (≈ 2.83 M rows, 79 columns).

## 6. How CIC-IDS-2017 is loaded automatically (`src/dataset.py`)

1. **Discovery:** every `*.csv` under the folder, recursively, sorted; missing
   official file names are listed.
2. **Validation per file** (header only, fast): encoding (UTF-8/BOM/Windows-1252),
   delimiter, `Label` column, ≥ 90 % of the 77 features after name normalisation
   (spaces, case, CICFlowMeter aliases). Each file printed `[OK ]` or `[BAD] <reason>`;
   invalid files stop training with `DatasetValidationError` listing all problems, or
   are skipped with `--skip-invalid`.
3. **Loading** only the needed columns as float32; a late `UnicodeDecodeError` is
   retried with Windows-1252.
4. **Cleaning** per file with counts: rows with NaN/±Infinity removed, exact duplicate
   rows removed, labels normalised (e.g. `Web Attack � Brute Force`) and mapped to 8
   classes; original labels kept for the per-label report.
5. Optional `--max-rows-per-class N` sampling (all rows of small classes kept).
6. Files are kept as separate segments (one capture day each) for the split.

## 7. Training architecture and configuration

- Input: windows of `TIMESTEPS = 10` consecutive flows × 77 features (minus
  constant features dropped at fit time); label = last flow.
- Network: `LSTM(64, return_sequences) → Dropout 0.3 → LSTM(32) → Dropout 0.3 →
  Dense(32, relu) → Dropout 0.15 → Dense(8, softmax)`, L2 1e-5, Adam 1e-3,
  sparse categorical cross-entropy.
- Split: contiguous blocks of 2,000 flows per file, assigned 70/15/15 to
  train/val/test, stratified by the rarest class in each block, seed 42. Windows never
  cross a block → no flow shared between splits. Exact-duplicate feature vectors
  across train/test are counted and reported separately ("unseen" metrics).
- Imbalance: each epoch samples ≤ 150,000 windows per class (fresh sample each epoch)
  + class weights capped at 20.
- Batches are built on the fly from the per-block arrays (`WindowedSplit` /
  `PyDataset`) — no window array is materialised.
- Callbacks: EarlyStopping (val loss, patience 5, restore best), ModelCheckpoint
  (best), ReduceLROnPlateau, CSVLogger, BackupAndRestore (resume).
- Threshold: lowest value ≥ 0.5 keeping benign false-positive rate ≤ 1 % on the full
  validation split. Rule: attack if 1 − P(Normal) ≥ threshold, class = top attack class.
- Reproducibility: seeds for Python/NumPy/TensorFlow; all values recorded in the manifest.
- CPU by default; GPU used automatically where TensorFlow supports it (Linux/WSL2).
- All values overridable in `.env` / command-line flags (see `.env.example`).

Measured resources (2-CPU Linux, synthetic CIC-shaped data, 700,000 rows ≈ 25 % of the
real dataset, 2 epochs): 273,698 windows per epoch, 33–40 s per epoch, 2.2 min total,
**peak memory 2.56 GB**. Full-dataset time/memory is an estimate, not a measurement
(`docs/TRAINING_GUIDE.md` §6).

## 8. Model saving and checkpoint locations

| Path | Content | Git |
|---|---|---|
| `models/model.keras` | full trained model | committed |
| `models/model.weights.h5` | weights only (fallback) | committed |
| `models/preprocessing.json` | feature order, medians, clip bounds, log/standardisation | committed |
| `models/model_manifest.json` | version, framework versions, classes, label map, threshold, architecture, training config, dataset summary, split blocks, test metrics, SHA-256 of every file | committed |
| `models/consistency_probe.npz` | 32 probe inputs + expected outputs | committed |
| `models/checkpoints/` | resume state + best epoch during training; deleted after success | ignored |
| `models/.staging-*` | atomic save area | ignored |
| `outputs/evaluation/` | report `.md/.json`, per-class/confusion `.csv`, ROC/PR/confusion `.png` | committed |
| `outputs/metrics_report.txt`, `outputs/history.csv`, `outputs/training_*.png` | summary, epoch history, curves | committed |
| `outputs/samples/heldout_<class>.csv` | real test-split flows for demos | ignored |

Saving is atomic (staging folder → rename) and followed by a full reload + probe
check; `models/` is untouched if anything fails. Git LFS is only needed above 50 MB
(the default model is ≈ 1–2 MB); `scripts/enable_git_lfs.ps1` sets it up.

## 9. Preprocessing and inference compatibility

- One code path (`src/pipeline.py`) prepares data for training, evaluation, uploads
  and live flows, using the saved `preprocessing.json`.
- Column names are resolved to the model's feature order (CIC-IDS-2017, Java
  CICFlowMeter V4, Python cicflowmeter spellings; fuzzy match ≥ 0.88 reported).
- Files with < 90 % of features are rejected (HTTP 400); otherwise missing/invalid
  cells are filled with training medians and reported (`csv_compatibility`,
  `reliability: degraded` if any feature is missing or > 1 % of cells imputed).
- Drift: the fraction of values outside the training clip range is reported; a
  warning appears above 20 %.
- Each flow is scored with the same 10-flow window construction as in training.
- Load-time checks: all files present, not Git LFS pointers, SHA-256 match, manifest
  schema, feature/class counts, input/output shapes, TensorFlow/Keras version
  (warning; weights fallback if `model.keras` can't be deserialised), and the
  consistency probe (max difference ≤ 0.001). Each failure has its own error type,
  message, fix hint and `/health` state; predictions return 503.
- A model retrained while the app runs is reloaded automatically.

## 10. Real-time detection improvements

New `src/live.py`: `--interface` (live), `--pcap`, `--watch-dir` (Java CICFlowMeter CSV
output), `--list-interfaces`, `--duration`, `--no-store`, `--no-alerts`, `--once`.
Packets → flows (python `cicflowmeter`, with fixes for scapy ≥ 2.6, flows emitted ~1 s
after FIN/RST or after 120 s idle) → same feature mapping, coverage and drift checks →
rolling 10-flow context → calibrated decision → `live_detections` table (dashboard
"Live monitor detections") and rate-limited alerts.

Tested: pcap with 249 packets → 55 flows scored, none rejected; live loopback capture
→ 10 HTTP flows scored ≈ 2 s after the traffic; database + dashboard path. **Not
tested:** Windows/Npcap, real attack traffic, accuracy on live traffic (the Python
flow meter differs from the Java tool in some features — see
`docs/REALTIME_DETECTION.md`).

## 11. Automated tests executed and results

Environment: Linux x86-64, 2 CPUs, Python 3.11.17 and 3.12.3, real libraries
(TensorFlow 2.16.2, Keras 3.15.1, scikit-learn 1.8.0, pandas 2.3.3, NumPy 1.26.4,
Flask 3.1, Streamlit 1.60, scapy 2.8, cicflowmeter 0.2.0).

| Run | Result |
|---|---|
| Python 3.11, with live-capture packages, `DEEPSHIELD_LIVE_TESTS=1` (as root) | **221 passed, 3 skipped**, 0 failed (2 min 20 s) |
| Python 3.12, without live-capture packages | **216 passed, 4 skipped**, 0 failed (2 min 54 s) |
| Clean-room check of the final ZIP (fresh extract, fresh Python 3.11 venv from `requirements-dev.txt`) | see §11a |

Skipped: the 3 `real_dataset` tests (no real CSVs), and on 3.12 the live-capture
module (scapy not installed there).

### 11a. Clean-room check of the delivered ZIP

Done on the final archive, in a new folder, with a new Python 3.11 venv:

1. Extracted 103 files. There are no caches, `.env`, databases, model files, pcaps or dataset files.
2. `git add -A`: no secrets and no dataset are tracked. Dummy files placed in `models/` were
   tracked, and dummy CSVs placed in `datasets/CIC-IDS-2017/` (including a sub-folder) were ignored.
3. `pip install -r requirements-dev.txt` installed cleanly and `pip check` reports no broken
   requirements. `pytest` gave 216 passed and 4 skipped.
4. `python app.py` with no trained model: `/health` reports the model state and `/predict`
   returns HTTP 503.
5. `python -m src.train` with `DATA_DIR` set to a synthetic test-only dataset ended with
   `TRAINING SUCCEEDED`. The **already running** app switched to `"model": "ready"` without a
   restart. A full-feature upload was scored, and the 13-column `test_files` upload returned HTTP 400.
6. **Another computer, simulated:** a copy containing only the git-tracked files (no dataset)
   was loaded under Python 3.11 and Python 3.12. It produced the same verdict, risk score and
   class probabilities as the training folder.

Steps 5–6 used synthetic data only, so they prove portability and do not measure accuracy.

Categories (`pytest -m <marker>`): unit, integration, smoke, real_dataset (skipped
without the dataset), live_network (opt-in, `DEEPSHIELD_LIVE_TESTS=1`, needs
root/Administrator), slow. Highlights: end-to-end `python -m src.train` subprocess;
resume after killing training at epoch 3; atomic save; detection of missing,
corrupted, LFS-pointer, incompatible and inconsistent artifacts; model trained in one
folder loaded from a copy elsewhere with identical predictions; app 503 → ready
hot-reload; `.gitignore` keeps `models/` and ignores the dataset; tests never touch the
real `models/`, `datasets/` or database.

PowerShell scripts were parsed with PowerShell 7 (0 errors); they were **not run on
Windows**.

## 12. Not validated without the real data

- Training on the real CIC-IDS-2017 files (run time, memory, convergence).
- Any accuracy, F1, FPR, ROC/PR figure for the real model.
- How well each attack class, especially rare ones, is detected.
- Behaviour of the calibrated threshold on real data.
- The real-dataset tests (`pytest -m real_dataset`) — written, skipped here.
- Live detection accuracy; Windows/Npcap capture; Docker build.

## 13. Remaining limitations

- CIC-IDS-2017 is a 2017 lab capture; results may not transfer to other networks.
- Infiltration (36 rows), Heartbleed (11) and SQL injection (21) are too rare to learn
  reliably (grouped as `Other` / `Web Attack`).
- `Destination Port` is a feature and may act as a shortcut; can be excluded via
  `EXCLUDED_FEATURES` for comparison.
- The duplicated `Fwd Header Length.1` column is excluded.
- Python cicflowmeter ≠ Java CICFlowMeter for some features; prefer `--watch-dir` with
  the Java tool for faithful features.
- Flask development server, no authentication.
- Docker image not built in this environment; no `LICENSE` file.

## 14. Installing dependencies (PowerShell)

```powershell
cd "$HOME\Desktop\DeepShield"
powershell -ExecutionPolicy Bypass -File .\setup.ps1          # app + training
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Dev     # + pytest
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Live    # + live capture (install Npcap too)
```

Manual: `py -3.11 -m venv venv; .\venv\Scripts\python.exe -m pip install --upgrade pip;
.\venv\Scripts\python.exe -m pip install -r requirements.txt`.

## 15. Adding the real dataset

```powershell
# 1. Download MachineLearningCSV.zip from https://www.unb.ca/cic/datasets/ids-2017.html
# 2. Extract into the prepared folder:
Expand-Archive "$HOME\Downloads\MachineLearningCSV.zip" -DestinationPath ".\datasets\CIC-IDS-2017"
# 3. Check: 8 CSV files
Get-ChildItem .\datasets\CIC-IDS-2017 -Recurse -Filter *.csv | Select-Object Name, Length
```

## 16. Start training

```powershell
powershell -ExecutionPolicy Bypass -File .\train.ps1
#   lighter:  powershell -ExecutionPolicy Bypass -File .\train.ps1 --max-rows-per-class 200000
#   resume after interruption: run the same command again; restart from zero: add --fresh
```

## 17. Verify successful training

```powershell
# console ends with "TRAINING SUCCEEDED" and lists the saved files
Get-ChildItem .\models          # model.keras, model.weights.h5, preprocessing.json, model_manifest.json, consistency_probe.npz
Get-Content .\outputs\evaluation\evaluation_report.md -TotalCount 60
$env:DEEPSHIELD_REAL_DATA="1"; .\venv\Scripts\python.exe -m pytest -m real_dataset
```

## 18. Evaluate the trained model

```powershell
.\venv\Scripts\python.exe -m src.evaluate                         # same held-out test split, reproduces the numbers
.\venv\Scripts\python.exe -m src.evaluate --csv .\my_labelled_flows.csv
```

## 19. Start DeepShield with the trained model

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1                # http://localhost:5000
curl.exe http://localhost:5000/api/model/status                   # "state": "ready"
curl.exe -F "file=@outputs\samples\heldout_DDoS.csv" http://localhost:5000/predict
.\venv\Scripts\streamlit.exe run dashboard.py                     # http://localhost:8501
```

Then publish (you run this; nothing is pushed automatically):
`docs/GITHUB_UPLOAD_GUIDE.md` Part B — `git add .`, check `git ls-files models`, commit,
push. A clone then runs with `.\setup.ps1` + `.\run.ps1`, no dataset needed.

---

## Addendum — publishing update (after the real training run)

Found while preparing the repository for GitHub: on Windows, `preprocessing.json`
and `model_manifest.json` are written with CRLF line endings and their SHA-256 is
recorded at training time. `.gitattributes` (`* text=auto`) would have stored them
with LF, so every clone on Linux/macOS/Docker would have failed the checksum check.
This was reproduced with a simulated Windows run and fixed with `models/** -text`
(byte-exact storage). Regression tests:
`tests/test_repository_layout.py::test_crlf_model_json_survives_commit_and_clone`
and `::test_model_files_are_stored_byte_exact`.

Also added:

- `python -m src.verify_model`, a read-only model check that needs no dataset;
- `scripts/check_github_ready.ps1`, a read-only pre-publish check covering the
  publish list, secrets, history, sizes, model loading and a fresh-clone test;
- a stricter `.gitignore`: all of `datasets/`, old `models/*.joblib`, root-level CSVs,
  pickles, archives and logs;
- evaluation plots and training curves are now committed.

The publishing procedure is in `docs/GITHUB_UPLOAD_GUIDE.md`.
