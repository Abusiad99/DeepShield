# DeepShield — Installation, Training & Running Guide (Windows PowerShell)

Exact steps for a clean Windows 10/11 (64-bit) computer. Every command is
typed into **PowerShell** (Start menu → type "PowerShell" → *Windows
PowerShell*). Lines starting with `#` are comments. You never need to
edit Python code.

There are two situations:

- **You train the model** (once): §1–§5, then §6.
- **You cloned a repository that already contains a trained model**
  (`models\` has 5 files): §1–§3, then go straight to §6. No dataset, no
  training.

---

## 1. Prerequisites

| Software | Version | Notes |
|---|---|---|
| **Python** | **3.11.x (recommended) or 3.12.x, 64-bit** | 3.13+ is NOT supported (no TensorFlow 2.16 wheels); 3.10 cannot run Keras 3.15 |
| Git | any recent | to clone / publish the repository |
| Disk | ~3 GB free (+ ~1.2 GB for the dataset if you train) | virtual environment ≈ 2.5 GB |
| RAM | 4 GB to run; 16 GB recommended to train on the full dataset | |
| Npcap | only for live capture | https://npcap.com ("WinPcap API compatible mode") |
| Docker Desktop | optional | only for the Docker route |

Install Python 3.11: download "Windows installer (64-bit)" from
https://www.python.org/downloads/windows/, tick **"Add python.exe to
PATH"**, *Install Now*. Then, in a **new** PowerShell window:

```powershell
py -3.11 --version                                               # -> Python 3.11.x
py -3.11 -c "import struct; print(struct.calcsize('P') * 8)"     # -> 64
```

---

## 2. Get the project

```powershell
# Option A: from the ZIP -- extract it, then:
cd "$HOME\Desktop\DeepShield"

# Option B: from GitHub
git clone https://github.com/<your-user>/DeepShield.git
cd DeepShield
```

All following commands run **inside the project folder** (the one with `app.py`).

---

## 3. Install

```powershell
.\setup.ps1              # venv + requirements.txt + .env (first time: several minutes, ~0.6 GB download)
.\setup.ps1 -Dev         # ... and pytest (automated tests)
.\setup.ps1 -Live        # ... and scapy + cicflowmeter (live / pcap monitoring)
```

If you see *"running scripts is disabled on this system"*:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` finds Python 3.11/3.12 (refuses other versions with a clear
message), creates `venv`, installs the requirements, creates `.env` from
`.env.example`, and checks that TensorFlow/Keras import correctly.

Manual alternative:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1          # blocked? Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt      # + requirements-dev.txt / requirements-live.txt as needed
Copy-Item .env.example .env
python -c "import tensorflow as tf, keras, sklearn; print(tf.__version__, keras.__version__, sklearn.__version__)"
#   expected: 2.16.x 3.15.x 1.8.x
```

---

## 4. Put the dataset in place (only if you train)

1. Download **`MachineLearningCSV.zip`** from
   https://www.unb.ca/cic/datasets/ids-2017.html (or run
   `.\venv\Scripts\python.exe download_dataset.py`).
2. Extract it and copy the 8 CSV files — or the whole `MachineLearningCVE`
   folder — into `datasets\CIC-IDS-2017\`:

```powershell
Expand-Archive "$HOME\Downloads\MachineLearningCSV.zip" -DestinationPath "datasets\CIC-IDS-2017"
Get-ChildItem datasets\CIC-IDS-2017 -Recurse -Filter *.csv | Select-Object Name, Length
#   8 files, e.g. Monday-WorkingHours.pcap_ISCX.csv ... Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

Sub-folders are fine; do not merge, rename or edit the files. The folder
is git-ignored — the dataset is never uploaded.

---

## 5. Train once

```powershell
.\train.ps1
#   faster / less memory:  .\train.ps1 --max-rows-per-class 200000
#   other options:         .\train.ps1 --help
```

Training prints each step (file validation, cleaning counts, split,
epochs, threshold, test metrics) and ends with **`TRAINING SUCCEEDED`**
and the paths of the saved files:

```
models\model.keras
models\model.weights.h5
models\preprocessing.json
models\model_manifest.json
models\consistency_probe.npz
outputs\evaluation\evaluation_report.md   (+ json, csv, plots)
outputs\samples\heldout_<class>.csv        (real held-out flows for testing uploads)
```

If it ends with `TRAINING FAILED`, the message explains why (e.g. a file
listed as `[BAD]`, not enough memory) and `models\` is unchanged.
If training is interrupted (Ctrl+C, power loss), run `.\train.ps1` again:
it resumes after the last finished epoch (`--fresh` starts over).

Details and how to read the metrics: [`TRAINING_GUIDE.md`](TRAINING_GUIDE.md).
To share the trained model through GitHub: [`MODEL_ARTIFACTS.md`](MODEL_ARTIFACTS.md).

---

## 6. Start the application

```powershell
.\run.ps1                # web app + API on http://localhost:5000
```

Expected start-up lines:

```
... | INFO | src.artifacts | Loaded trained model 2026xxxx-xxxxxx (77 features, 8 classes, attack threshold 0.xxx)
... | INFO | __main__ | Open http://localhost:5000 in your browser.
```

If `models\` is empty, the log and the start page say **"No trained
model is available"** and predictions return HTTP 503 — the app never
predicts with an untrained model. A model trained while the app runs is
picked up automatically on the next request.

Dashboard — open a **second** PowerShell window:

```powershell
cd "$HOME\Desktop\DeepShield"
.\venv\Scripts\streamlit.exe run dashboard.py       # http://localhost:8501
```

Live monitoring (optional, **Administrator** PowerShell, after `.\setup.ps1 -Live` and Npcap):

```powershell
.\venv\Scripts\python.exe -m src.live --list-interfaces
.\venv\Scripts\python.exe -m src.live --interface "Ethernet"
.\venv\Scripts\python.exe -m src.live --pcap C:\captures\traffic.pcap
```

See [`REALTIME_DETECTION.md`](REALTIME_DETECTION.md) for what is and is not validated.

---

## 7. Access

| What | URL |
|---|---|
| Web app (upload & analyse) | http://localhost:5000 |
| Health check | http://localhost:5000/health |
| Model status | http://localhost:5000/api/model/status |
| Dashboard | http://localhost:8501 |

---

## 8. Verify that it works

1. **Model status:**

```powershell
.\venv\Scripts\python.exe -m src.verify_model          # works without the app and without the dataset -> MODEL READY
curl.exe http://localhost:5000/api/model/status
#   {"state": "ready", "version": "...", "classes": [...], "attack_threshold": ...}
#   or {"state": "not_trained", "error": "...", "hint": "..."}
```

2. **Upload a real held-out file** (exists after training on your computer):
   browser → http://localhost:5000 → choose
   `outputs\samples\heldout_DDoS.csv` → **Analyze File**. The result shows
   the verdict, risk score, per-class flow counts and — because the file
   has labels — how many flows were classified correctly.

```powershell
curl.exe -F "file=@outputs\samples\heldout_DDoS.csv" http://localhost:5000/predict
curl.exe -F "file=@test_files\test_10_invalid_missing_columns.csv" http://localhost:5000/predict
#   HTTP 400 "Prediction is not possible: ..." (expected: not a full flow export)
```

   On a computer that only cloned the repository, `outputs\samples\` does
   not exist (not committed); use your own CICFlowMeter CSV instead.

3. **Automated tests** (`.\setup.ps1 -Dev` first):

```powershell
.\venv\Scripts\python.exe -m pytest                 # a few minutes; all should pass, real-data tests are skipped
.\venv\Scripts\python.exe -m pytest -m unit         # fast subset
$env:DEEPSHIELD_REAL_DATA="1"; .\venv\Scripts\python.exe -m pytest -m real_dataset   # with the dataset
```

4. **Logs:** `Get-Content logs\app.log -Tail 20`

Stop the app with **Ctrl+C**.

---

## 9. Docker (optional)

```powershell
Copy-Item .env.example .env
docker compose up --build        # web app :5000, dashboard :8501
docker compose down
```

`models\`, `datasets\` and `outputs\` are mounted from the project folder.
(Not tested in the build environment.)

---

## 10. Troubleshooting

| Error / symptom | Cause and fix |
|---|---|
| `No matching distribution found for tensorflow` | Python 3.13+ or 32-bit Python. Install 64-bit Python 3.11, delete `venv`, run `.\setup.ps1` again. |
| `py : The term 'py' is not recognized` | Reinstall Python with the launcher, or make sure `python --version` prints 3.11/3.12. |
| "running scripts is disabled" | `powershell -ExecutionPolicy Bypass -File .\run.ps1` |
| "No trained model is available" | Train (§4–§5) or clone/pull a repository that contains `models\`. |
| "Trained model is incomplete; missing file(s)" | All 5 files of `models\` must come from the same run: `git checkout -- models` or retrain. |
| "... are Git LFS pointer files" | `git lfs install; git lfs pull` |
| "does not match the checksum recorded at training time" | A model file was changed or partly copied — restore it or retrain. |
| "cannot be loaded with the installed TensorFlow/Keras" | `.\venv\Scripts\pip.exe install -r requirements.txt` (Python 3.11/3.12). |
| "consistency check failed" | Files from different runs or a broken install — restore `models\` from one run, reinstall requirements. |
| Training: "NO REAL CIC-IDS-2017 DATA FOUND" | CSVs not in `datasets\CIC-IDS-2017\` (§4). |
| Training: file listed as `[BAD]` | Read the reason (not a CIC-IDS-2017 CSV, truncated download, …); replace the file or add `--skip-invalid`. |
| Training: `MemoryError` / computer freezes | `.\train.ps1 --max-rows-per-class 200000`, close other programs. |
| Upload: "only N of the model's 77 flow features" | Not a CICFlowMeter flow export (e.g. the 13-column files in `test_files\`). |
| Result warns "outside the range seen in training" | Traffic differs from CIC-IDS-2017; treat the prediction with caution. |
| `python -m src.live`: "needs the optional live-capture packages" | `.\setup.ps1 -Live`; install Npcap; Administrator PowerShell. |
| `OSError: [WinError 10048]` | Port in use: `PORT=5001` in `.env`. |
| Other devices cannot connect | `HOST=0.0.0.0` in `.env` and allow the port in Windows Defender Firewall. |
| `curl` prints an "Invoke-WebRequest" error | Type `curl.exe`. |
| Email alerts not sent | Check `logs\app.log`; Gmail needs 2-step verification + App Password (port 587). |
| Firestore: `/api/cloud/health` says `"unavailable"` | Read its `detail`; usually a wrong `FIRESTORE_CREDENTIALS_PATH`. |
