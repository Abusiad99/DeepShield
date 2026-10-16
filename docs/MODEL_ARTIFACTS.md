# Train once, share the trained model

Goal: train DeepShield **once** on your computer with the real CIC-IDS-2017
data, commit the trained files, and let anyone who clones the repository
run the trained model — without the dataset and without retraining.

## 1. What training saves

`python -m src.train` writes these files to `models/` (only after training,
evaluation and a reload check all succeeded — an interrupted or failed run
never leaves a half-updated folder):

| File | Why it is needed |
|---|---|
| `model.keras` | the trained LSTM: architecture + **learned weights** |
| `model.weights.h5` | the learned weights alone (used if `model.keras` can't be read by a different Keras version; the architecture is then rebuilt from the manifest) |
| `preprocessing.json` | feature order (77 CIC-IDS-2017 flow features → model inputs), medians for missing values, clip bounds, log/standardisation parameters — **fitted on the training split only** |
| `model_manifest.json` | model version, Python/TensorFlow/Keras versions, class list and label mapping, attack threshold calibrated on validation data, architecture, training configuration, dataset summary, split definition, test metrics, SHA-256 checksums of all files |
| `consistency_probe.npz` | 32 fixed probe inputs + the probabilities recorded at save time |

Format choice: this project uses TensorFlow/Keras, so the native `.keras`
/ `.weights.h5` formats are used (`.pt/.pth` are PyTorch formats).
Preprocessing is plain JSON instead of `.joblib` pickles: it loads
identically with any scikit-learn version and cannot execute code.

Evaluation reports go to `outputs/` (see `docs/TRAINING_GUIDE.md`).

## 2. Commit and push the trained model

```powershell
.\venv\Scripts\python.exe -m src.verify_model                          # MODEL READY
powershell -ExecutionPolicy Bypass -File .\scripts\check_github_ready.ps1   # READY TO PUBLISH
git add models outputs
git status          # must list the 5 files in models/ - and NO dataset CSVs
git commit -m "Add trained DeepShield model <version>"
git push
```

`.gitignore` is set up for exactly this:

- **committed:** `models/model.keras`, `models/model.weights.h5`,
  `models/preprocessing.json`, `models/model_manifest.json`,
  `models/consistency_probe.npz`, `outputs/metrics_report.txt`,
  `outputs/history.csv`, `outputs/training_*.png`, `outputs/evaluation/*`
- **never committed:** everything in `datasets/` except its README (the ~1 GB
  dataset), `models/checkpoints/`, old `models/*.joblib`, `outputs/samples/`
  (dataset rows), `.env`, `credentials/`, `database/*.db`, logs, virtual
  environments, `*.zip`, `*.pcap`, CSV files in the project root

`.gitattributes` stores `models/**` **byte-exact** (`-text`). This matters:
on Windows the JSON files are written with CRLF line endings and their
SHA-256 is recorded in the manifest; with Git's normal line-ending
conversion every clone on Linux/macOS/Docker would fail the checksum check.
The rule must be in place before `models/` is first added to Git.

Check before pushing:

```powershell
git check-ignore -v models/model.keras            # prints nothing  = will be committed
git check-ignore -v datasets/CIC-IDS-2017/x.csv   # prints a rule   = ignored
```

## 3. Git LFS — only for large models

The default model is about 1–2 MB, far below GitHub's limits (warning at
50 MB, hard limit 100 MB per file), so **Git LFS is not needed**.
`python -m src.train` prints a note if any model file exceeds
`LFS_RECOMMENDED_MB` (50 MB, e.g. after enlarging the network). Then:

1. Install Git LFS: https://git-lfs.com
2. Run `powershell -ExecutionPolicy Bypass -File .\scripts\enable_git_lfs.ps1`
   (tracks `models/*.keras`, `*.h5`, `*.npz` with LFS and re-adds them)
3. Commit and push. Everyone cloning needs Git LFS (`git lfs install`)
   — if they don't have it, DeepShield detects the LFS pointer files and
   tells them to run `git lfs pull`.

## 4. On another computer

```powershell
git clone https://github.com/<you>/DeepShield.git
cd DeepShield
.\setup.ps1
.\run.ps1          # loads and verifies models/ automatically
```

No dataset and no training are needed. On start-up DeepShield:

1. checks that all 5 files exist (otherwise: "Trained model is incomplete; missing file(s) …");
2. detects Git LFS pointer files ("run git lfs pull");
3. verifies every SHA-256 checksum ("does not match the checksum recorded at training time");
4. checks the manifest format, feature count, class count and model input/output shapes;
5. compares installed vs. saved TensorFlow/Keras versions (warning) and, if
   `model.keras` cannot be read, rebuilds the network from the manifest and
   loads `model.weights.h5`;
6. runs the consistency probe and requires the same probabilities as at
   training time (max difference ≤ `PROBE_TOLERANCE`, default 0.001) —
   this catches files from different runs or a broken environment;
7. only then enables predictions. The version is shown on the web page,
   in `GET /api/model/status`, in every prediction and in the history.

If any check fails, the app keeps running, shows the exact error and how
to fix it, and answers prediction requests with HTTP 503. It **never**
falls back to an untrained model.

Status check from the command line:

```powershell
curl.exe http://localhost:5000/api/model/status
```

## 5. Replacing the model

Run `python -m src.train` again. The new files replace the old ones
atomically; a running app notices the change and loads the new model on
its next request (no restart needed). Commit the new files to publish it.
