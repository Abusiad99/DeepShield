# Training and evaluating DeepShield on CIC-IDS-2017

## 1. Prerequisites

- Python 3.11 or 3.12 (64-bit), dependencies installed (`.\setup.ps1`)
- The real dataset in `datasets/CIC-IDS-2017/` — see
  [`datasets/CIC-IDS-2017/README.md`](../datasets/CIC-IDS-2017/README.md)
- RAM: 16 GB recommended for the full dataset (see §6); less with
  `--max-rows-per-class`
- CPU is enough. TensorFlow 2.16 has no native-Windows GPU support; a GPU
  is used automatically under Linux/WSL2 when CUDA is set up.

## 2. Train

```powershell
.\train.ps1                       # = python -m src.train
```

Useful options (no code changes needed; the same values can be set in `.env`):

| Option | Effect |
|---|---|
| `--max-rows-per-class 200000` | keep about N rows per class (faster, less RAM); all rows of small classes are kept |
| `--epochs 10` | maximum epochs (default 30; early stopping usually ends sooner) |
| `--batch-size 1024` | batch size (default 512) |
| `--data-dir D:\cicids` | dataset folder elsewhere |
| `--skip-invalid` | train on valid files even if some CSVs fail validation |
| `--fresh` | ignore an interrupted run and start from epoch 1 |
| `--seed 7` | different random seed (default 42, fully reproducible) |

**Interrupted?** Run the same command again: training resumes after the
last finished epoch (state in `models/checkpoints/`). Nothing in
`models/` changes until a run finishes successfully.

## 3. What happens (printed step by step)

1. **Discover & validate** every `*.csv` under the dataset folder (any
   depth). Each file is listed `[OK ]` / `[BAD]` with the reason; missing
   official files are listed. Invalid files stop training (or are skipped
   with `--skip-invalid`).
2. **Clean** per file: column names normalised; the 77 flow features
   (78 minus the duplicated "Fwd Header Length.1") converted to float32;
   rows with NaN/Infinity removed; exact duplicate rows removed — all
   counts printed and stored in the manifest. Labels are mapped to 8
   classes: Normal, DoS, DDoS, PortScan, Brute Force, Web Attack, Bot,
   Other (Infiltration, Heartbleed); original labels are kept for the
   per-label report.
3. **Split without leakage.** Each file (one capture day) is cut into
   contiguous blocks of 2,000 flows. Whole blocks go to train (70 %),
   validation (15 %) or test (15 %), stratified by the rarest class in the
   block, so every class that spans ≥ 3 blocks appears in all three.
   Windows are built only inside a block: no flow is shared between
   splits. Test flows whose feature vector also occurs in training are
   counted and reported separately ("unseen" metrics).
4. **Preprocess (training split only).** Constant features dropped;
   per-feature 0.1 %/99.9 % clipping; signed log transform; standardisation.
   Saved as JSON and reused unchanged at inference.
5. **Train the LSTM** on windows of 10 consecutive flows (label = last
   flow). Each epoch uses all windows of small classes and a fresh random
   sample of at most 150,000 windows of each large class (so every epoch
   is fast and all data is seen over time), class weights capped at 20,
   L2 + dropout, early stopping on validation loss (patience 5, best
   weights restored), learning-rate reduction, best-checkpoint saving.
6. **Calibrate the attack threshold** on the full validation split: the
   lowest threshold (≥ 0.5) with a benign false-positive rate ≤ 1 %. A
   flow is an attack when P(attack) = 1 − P(Normal) ≥ threshold; its class
   is then the most likely attack class.
7. **Evaluate on the untouched test split** → `outputs/evaluation/`.
8. **Save** model, weights, preprocessing, manifest and consistency probe
   to `models/` atomically, reload them exactly like the app does, and
   print every saved path.

The run ends with `TRAINING SUCCEEDED`, the test metrics, weak classes,
the saved file paths and sizes, and the report paths — or with
`TRAINING FAILED` and the reason (exit code 1; `models/` unchanged).

## 4. Verify the training

- The console shows `TRAINING SUCCEEDED` and 5 files under `models/`.
- `outputs/evaluation/evaluation_report.md` exists; check macro F1,
  attack detection rate, false-positive rate and the "Weak attack
  categories" section.
- `python -m src.evaluate` re-builds the same test split from the dataset
  and must reproduce the same numbers.
- `.\run.ps1` → the start page shows "Trained model <version> loaded";
  `curl.exe http://localhost:5000/api/model/status` returns `"state": "ready"`.
- Upload `outputs/samples/heldout_DDoS.csv` (real held-out flows) — the
  result page also compares predictions with the file's own labels.
- Optional: `$env:DEEPSHIELD_REAL_DATA="1"; pytest -m real_dataset`.

## 5. Evaluate

```powershell
python -m src.evaluate                       # same test split as training (needs the dataset)
python -m src.evaluate --csv my_flows.csv    # any labelled CIC-IDS-2017 / CICFlowMeter CSV
```

Metrics: accuracy; precision, recall and F1 (macro and weighted); per-class
report; confusion matrix; false-positive rate, false-negative rate and
attack detection rate (attack vs benign); ROC-AUC and PR-AUC (binary and
one-vs-rest per class); detection rate per original label (e.g. "DoS
slowloris", "Web Attack – Sql Injection"); weak classes (F1 < 0.80 or
< 50 test samples); metrics on test flows not seen in training; inference
latency (single flow and batch) and process memory.

How to read them honestly: CIC-IDS-2017 is a lab dataset; very high test
scores are common and do not guarantee the same performance on other
networks. Check the "unseen" section (identical flows in train and test
inflate scores), the weak classes, and the false-positive rate (at 1 %,
a network with 1 million benign flows/day would still raise ~10,000
false flow-level alarms — the app's file-level verdict and alert
threshold exist for this reason).

## 6. Resources (measured on a 2-CPU Linux machine)

| Item | Measurement |
|---|---|
| LSTM training throughput | ~7,000–11,000 windows/s at batch 512 (CPU, 77 features) |
| Scale test: 700,000 rows × 77 features (≈ 25 % of the real dataset, synthetic CIC-shaped data), 2 epochs | 273,698 class-capped windows per epoch, 33–40 s per epoch, **2.2 min total**, **peak memory 2.56 GB** (whole process, incl. loading, evaluation, saving) |
| Full real dataset (≈ 2.8 M rows) | estimated ~0.5 M windows per epoch (≈ 1–1.5 min/epoch on 2 CPUs), peak memory roughly 6–10 GB; up to 30 epochs with early stopping → expected well under 1 hour — **not measured** (dataset unavailable in the build environment) |

The scale test measures time and memory only. Its accuracy numbers are
meaningless (synthetic data) and are not reported anywhere as model
performance.

## 7. Changing the setup

Hyper-parameters (`LSTM_UNITS`, `DROPOUT_RATE`, `TIMESTEPS`,
`TARGET_FPR`, `EPOCH_WINDOWS_PER_CLASS`, …) can be set in `.env` — see
`.env.example`. Every value used is recorded in `models/model_manifest.json`.
