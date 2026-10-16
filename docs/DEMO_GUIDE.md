# Demo Guide — Recording or Presenting the Functional Prototype

The course requires a **Functional Prototype** deliverable: a working
demo, either a video recording or a live presentation. This project
cannot record a video for you, but this guide gives you the exact
script and commands to produce one in under 5 minutes, showing both
integrated technologies (AI + Cloud) working together.

## Before you record

1. `pip install -r requirements.txt` (Python 3.11 or 3.12)
2. Optional but recommended for the cloud portion: set up Firestore
   and fill in `.env` per the "Cloud Integration" section of
   `README.md`. If you skip this, the demo still works — the cloud
   endpoints will show `"source": "local_fallback"` instead of
   `"source": "firestore"`, which is itself worth narrating (it shows
   the graceful-fallback design working).
3. `python app.py` — leave it running in one terminal.

## Suggested script (~4–5 minutes)

**1. Show the running app (30s)**
- Open `http://localhost:5000` in a browser. Narrate: "This is
  DeepShield, an LSTM-based intrusion detection system trained on the
  CIC-IDS-2017 dataset."

**2. Run a real prediction — the AI half (60s)**
- Upload a CSV through the web form and point out the result: predicted
  class, confidence, risk score, and "Flows analyzed / classified as
  attack". Narrate: "This came from a trained LSTM model, not a rule
  engine — `models/model.keras`, trained on CIC-IDS-2017 — and every row of the file was scored."
- **Use the held-out sample files.** Training writes
  `outputs/samples/heldout_<class>.csv` (e.g. `heldout_DDoS.csv`,
  `heldout_PortScan.csv`, `heldout_Normal.csv`): real CIC-IDS-2017 flows
  from the **test split**, which the model never saw during training.
  Because they keep their `Label` column, the result page also shows how
  many flows were classified correctly — narrate that number honestly.
- The hand-made files in `test_files/` are rejected with a clear message
  (only 13 of 77 features) — useful to show input validation, not
  detection.
- Optional: show `GET /api/model/status` (model version, threshold, test
  metrics) and `outputs/evaluation/evaluation_report.md`.

**3. Show it was saved locally (30s)**
- `streamlit run dashboard.py` in a second terminal, open the URL it
  prints. Point out the new row in "Prediction History" and the
  updated KPIs.

**4. Show the cloud half (90s)**
- In a third terminal (on Windows use `curl.exe`, not `curl`):
  ```powershell
  curl.exe http://localhost:5000/api/cloud/health
  curl.exe http://localhost:5000/api/cloud/history
  curl.exe http://localhost:5000/api/cloud/statistics
  curl.exe http://localhost:5000/api/cloud/analytics
  ```
- Narrate what `"source"` says in each response:
  - `"firestore"` — the prediction really is in Google Cloud Firestore;
    open the Firestore console to show the `predictions` collection
    document live, if you configured it.
  - `"local_fallback"` — narrate that this is intentional graceful
    degradation, not a broken feature: "If Firestore were down right
    now, the API would still answer correctly from local data instead
    of failing."

**5. Show resilience (60s) — optional but strong**
- Temporarily set `FIRESTORE_CREDENTIALS_PATH` to a bad path in `.env`
  and restart the app. Show that `/predict` still works and
  `/api/cloud/health` reports `"status": "unavailable"` with a clear
  reason, rather than the app crashing.

**6. Wrap-up (30s)**
- Point at `docs/ARCHITECTURE.md` on screen briefly and summarize the
  two technologies and how the prediction flows from one into the
  other.

## What to submit

- The recording (screen capture is fine), **or**
- A live walkthrough following this same script during your
  presentation slot.

Either way, reference this script in your submission so graders can
follow along against the rubric's "Integration Quality" and
"Functional MVP" criteria.
