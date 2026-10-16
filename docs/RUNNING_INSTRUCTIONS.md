# 🛡️ DeepShield — Step-by-Step Running Instructions

DeepShield needs a **trained model** in `models/`. Either:

- the repository you cloned already contains one (5 files in `models/`) →
  install and run, no dataset needed; or
- you train it once yourself on the real CIC-IDS-2017 dataset.

Without a model the app still starts, but says "No trained model is
available" and makes no predictions.

> Full reference: [README](../README.md) · detailed Windows guide:
> [WINDOWS_SETUP_GUIDE.md](WINDOWS_SETUP_GUIDE.md)

---

## 1️⃣ Requirements

- **Python 3.11 or 3.12, 64-bit** (3.13+ has no TensorFlow 2.16 wheels;
  Keras 3.15 needs ≥ 3.11).
- Windows 10/11, macOS or Linux; 4 GB RAM to run, 16 GB recommended to
  train on the full dataset.

---

## 2️⃣ Windows (PowerShell)

```powershell
cd C:\Users\<you>\Desktop\DeepShield
.\setup.ps1                 # once: venv, packages, .env
.\train.ps1                 # once, only if models\ is empty (needs datasets\CIC-IDS-2017\)
.\run.ps1                   # start -> http://localhost:5000
```

Scripts blocked? `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
(same for the others). Stop the server with `Ctrl+C`.

## 3️⃣ macOS / Linux

```bash
cd DeepShield
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.train          # only if models/ is empty
python app.py
```

---

## 4️⃣ Training (once)

1. Download `MachineLearningCSV.zip` from
   https://www.unb.ca/cic/datasets/ids-2017.html (or `python download_dataset.py`).
2. Extract the CSVs into `datasets/CIC-IDS-2017/` (sub-folders allowed).
3. `.\train.ps1` (or `python -m src.train`; `--max-rows-per-class 200000`
   for a faster, lighter run).
4. Wait for `TRAINING SUCCEEDED`. A running app loads the new model
   automatically.

See [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for the steps, options and metrics.

---

## 5️⃣ How to use (first-time user)

1. Open http://localhost:5000 — the page shows which model is loaded.
2. Choose a **flow CSV** (CIC-IDS-2017 or CICFlowMeter export). After
   training, real held-out files are in `outputs/samples/`.
3. Click **"🔍 Analyze File"**. The result shows:
   - the file verdict (Normal or the attack type) and confidence,
   - a 0–100 risk score and an alert banner,
   - flows analysed, attack flows, per-class counts and the most
     suspicious rows,
   - compatibility/reliability warnings (missing features, values outside
     the training range),
   - if the file has a `Label` column: how many flows were classified
     correctly.

Extras:

- Dashboard: `streamlit run dashboard.py` → http://localhost:8501
- JSON API: `curl.exe -F "file=@outputs\samples\heldout_DDoS.csv" http://localhost:5000/predict`
- Model status: `curl.exe http://localhost:5000/api/model/status`
- Live / pcap: `python -m src.live --pcap capture.pcap` (see [REALTIME_DETECTION.md](REALTIME_DETECTION.md))

The hand-made files in `test_files/` have only 13 columns and are
rejected on purpose (see `test_files/README_TEST_FILES.md`).

---

## 6️⃣ Common problems

- **"No trained model is available"** → train, or pull `models/` from the repository.
- **"incomplete" / "checksum" / "Git LFS pointer" / "consistency check failed"** →
  restore all files of `models/` from one training run (`git lfs pull` if LFS is used) or retrain.
- **`No matching distribution found for tensorflow`** → Python 3.13+ or 32-bit; install 64-bit Python 3.11.
- **"NO REAL CIC-IDS-2017 DATA FOUND"** → CSVs not in `datasets/CIC-IDS-2017/`.
- **Upload: "only N of the model's 77 flow features"** → not a full flow export.
- **Port 5000 busy** → `PORT=5001` in `.env`.

---

## 7️⃣ Project structure

```
DeepShield/
├── app.py · dashboard.py · download_dataset.py
├── setup.ps1 · train.ps1 · run.ps1 · scripts/enable_git_lfs.ps1
├── requirements.txt (+ -dev, -live)
├── src/                    # dataset, split, preprocessing, model, training, evaluation, artifacts, prediction, live
├── templates/, static/     # web pages
├── datasets/CIC-IDS-2017/  # real CSVs go here (git-ignored)
├── models/                 # trained model (committed after training)
├── outputs/                # evaluation reports, held-out samples
├── test_files/             # hand-made validation files
└── tests/                  # pytest suite
```
