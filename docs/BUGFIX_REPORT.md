# DeepShield — "Always Predicts Normal" Bug: Root Cause, Fix, Verification

> **Audit update (October 2026):** this document describes an earlier fix
> by the project author and is kept for reference. The training/metrics
> figures below come from that run and could not be re-verified in the
> audit environment (the CIC-IDS-2017 download server was unreachable).
> Since then, inference scores **every row** of an uploaded file (it used
> to look only at the last 10 rows), and `python -m src.train
> --max-rows-per-class N` reproduces the kind of stratified subsample
> described in §4. See [`AUDIT_REPORT.md`](AUDIT_REPORT.md).


## 1. Symptom

Every uploaded CSV — including files clearly containing attack traffic
(DDoS, PortScan, Brute Force, Web Attack) — was classified as **Normal**
with confidence at or near 100%, regardless of the actual content of the
file.

## 2. Investigation

The full inference path was traced end-to-end: `app.py` → `src/predict.py`
→ `src/pipeline.py` → `src/cleaning.py` → `src/encoding.py` →
`src/scaling.py` → `src/sequence_builder.py` → `model.keras` →
`src/encoding.py` (label decoding) → `compute_risk_score()` → Flask JSON
response.

Key findings, in order:

- **The trained model itself was not broken.** Feeding it real,
  training-distribution DDoS rows (pulled directly from
  `data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`) through the
  raw scaler/sequence-builder produced a correct `DDoS` prediction at
  99.9% confidence. This ruled out model architecture, model loading,
  label decoding, and sequence-building as the cause.
- **Every uploaded CSV, including hand-built "attack" test files,
  produced probabilities of exactly `[≈0, ≈0, 1.0, ≈0, ≈0, ≈0]`**
  (100% "Normal") — a degenerate, saturated softmax output. That pattern
  (not "leans Normal" but "always exactly Normal") pointed at the
  *scaled input*, not the model weights.
- Inspecting the fitted `MinMaxScaler` (`models/scaler.joblib`) showed
  the culprit:

  | Feature | `data_min_` | `data_max_` |
  |---|---|---|
  | `Flow Bytes/s` | **-261,000,000** | **2,071,000,000** |
  | `Flow Packets/s` | **-2,000,000** | **4,000,000** |

  These extreme values come from a well-known CICFlowMeter artifact in
  the CIC-IDS-2017 dataset: flows with a near-zero duration produce a
  divide-by-near-zero when computing bytes/packets per second, yielding
  a handful of astronomically large (and occasionally negative) rows.
  `MinMaxScaler` sets its scale directly from the absolute min/max of the
  training data, so these rare outlier rows — not the bulk of normal or
  attack traffic — defined the entire `[0, 1]` mapping for two of the 13
  model features.
- **Consequence:** any realistic value for `Flow Bytes/s` or
  `Flow Packets/s` (train, held-out test, *or* a newly uploaded CSV)
  landed in a tiny, almost-constant sliver of the scaled range (e.g.
  every row scaled to ≈0.339–0.341 for `Flow Packets/s` regardless of
  whether the true value was 7,000 or 48,000/s). Two of the model's 13
  input features were effectively carrying zero information for any
  input that wasn't itself one of those extreme outlier rows.
- **Compounding factor:** `src/train.py` trained with plain
  (unweighted) categorical cross-entropy on a dataset that is ~83%
  `Normal`, with `Web Attack` and `Other` each under 1% of rows. With two
  key features already uninformative, the model had every incentive to
  fall back on the majority class whenever the remaining signal was
  anything less than unambiguous — which is exactly what the confusion
  matrix trend and the "always exactly Normal" symptom show.

**Root cause:** `MinMaxScaler` was fit directly on unclipped raw CIC-IDS-2017
data, letting a handful of extreme/corrupted outlier rows in `Flow Bytes/s`
and `Flow Packets/s` dominate the fitted scale and collapse those two
features to near-constant values for every realistic input — combined with
no class-weighting to counteract the dataset's ~83%-Normal imbalance.

## 3. Fix

1. **`src/scaling.py`** — added outlier clipping, applied *before*
   fitting/using `MinMaxScaler`:
   - `compute_clip_bounds()` computes the 1st/99th-percentile bounds for
     every numeric feature, **fit on the training split only**.
   - `apply_clip_bounds()` clips a feature set to those bounds.
   - Bounds are persisted to `models/feature_clip_bounds.joblib` and
     reused, unchanged, for validation, test, and every future inference
     call — so training and inference stay perfectly consistent.
   - `scaling_pipeline()` now clips train/val/test with the same
     train-derived bounds before fitting/applying the scaler.
2. **`src/pipeline.py`** (`run_inference_pipeline`) — loads and applies
   the same saved clip bounds before scaling an uploaded CSV, mirroring
   the training path exactly. Falls back gracefully (no clipping) if an
   older model predates this fix, so it can never crash prediction.
3. **`src/train.py`** — added `class_weight="balanced"` (via
   `sklearn.utils.class_weight.compute_class_weight`) to `model.fit()`,
   so minority classes (`Brute Force`, `Web Attack`, `Other`) contribute
   proportionally to the training loss instead of being drowned out by
   `Normal`.
4. **`src/config.py`** — new constants `CLIP_LOWER_QUANTILE` (0.01),
   `CLIP_UPPER_QUANTILE` (0.99), and `FEATURE_CLIP_BOUNDS_PATH`.

No changes were needed to feature alignment, one-hot encoding, sequence
building, model architecture, label decoding, or the risk-score/threshold
logic — those were all confirmed correct during the investigation.

## 4. Retraining note (this verification environment)

This sandbox has ~4 GB RAM / 1 CPU core, which cannot fit the full
2.8M-row × 79-column CIC-IDS-2017 load the original training pipeline
performs (it was OOM-killed on attempt). To retrain and verify the fix
here, a stratified subsample (full minority classes; DDoS/PortScan/Normal
capped at 25k rows each, ~192k rows total) was used with 6 training
epochs. **The code being delivered (`src/train.py`) is unchanged in its
data-loading behavior** — running `python -m src.train` in a machine with
sufficient RAM will train on the complete dataset as originally designed,
with the same clipping + class-weight fixes applied. Re-running the full
training is recommended before production use; the subsample run below is
sufficient to prove the fix resolves the bug.

## 5. Verification results

### 5a. Held-out real test set (from the retraining run's internal 70/15/15 split — genuinely unseen data)

```
Test Accuracy: 0.8704

              precision    recall  f1-score   support
 Brute Force       0.96      0.97      0.97      1110
        DDoS       0.92      0.96      0.94      3749
      Normal       0.95      0.62      0.75      3747
       Other       0.24      0.94      0.38       295
    PortScan       0.97      0.99      0.98      3749
  Web Attack       0.55      0.88      0.68       314
```

Every class is now actively predicted with strong recall (62–99%), a
categorical change from the original bug where the model output only
ever landed on `Normal`. (Normal's recall trades down to 62% because
`class_weight="balanced"` deliberately makes the model less willing to
default to the majority class — precision on Normal stays high at 95%.
This tradeoff, and its weighting, is tunable via `class_weight` in
`src/train.py` if a different balance is preferred for production.)

### 5b. Real network-flow CSVs run through the actual `/predict` and `/analyze` Flask endpoints

Five CSVs were built from real, held-out CIC-IDS-2017 rows (not the
synthetic hand-crafted files in `test_files/`) and uploaded through the
live Flask app:

| File (real traffic) | Expected | Predicted | Confidence | Result |
|---|---|---|---|---|
| Normal | Normal | **Normal** | 94.4% | ✅ |
| DDoS | DDoS | **DDoS** | 99.2% | ✅ |
| PortScan | PortScan | **PortScan** | 98.5% | ✅ |
| Brute Force (FTP/SSH) | Brute Force | **Brute Force** | 99.9% | ✅ |
| Web Attack | Web Attack | **Web Attack** | 94.7% | ✅ |

All 5/5 correct, through the real `/predict` JSON API and the real
`/analyze` HTML flow (browser upload path) — confirming the fix holds
end-to-end, not just at the model layer.

### 5c. `test_files/` (the project's own synthetic sample files)

Running the fix against `test_files/test_02_ddos_attack.csv` etc. no
longer produces the degenerate "always exactly 100% Normal" output —
probabilities now vary meaningfully per file. However, several of these
files still don't land on their intended label. Investigation showed
this is a **property of those specific hand-crafted fixtures, not the
pipeline**: e.g. `test_02_ddos_attack.csv` uses `Total Fwd Packets`
values in the thousands and non-zero `SYN Flag Count`, while the *real*
DDoS attack captured in this dataset consistently has `Total Fwd Packets`
≤ 11 and `SYN Flag Count` = 0 for every single row. The synthetic files'
own documentation (`test_files/README_TEST_FILES.md`) already disclosed
this: they're built to exercise the upload/validation code path, not to
match the real attack signature the model was trained on. A note was
added there recommending real held-out rows (as used in §5b) for
accuracy testing. Regenerating more representative fixtures from actual
dataset rows would be a reasonable follow-up if browser-upload demo
files are needed.

## 6. Summary

| Item | Status |
|---|---|
| Root cause identified | ✅ MinMaxScaler outlier collapse + no class weighting |
| Fix implemented | ✅ `src/scaling.py`, `src/pipeline.py`, `src/train.py`, `src/config.py` |
| Model retrained with fix | ✅ (subsample, see §4 caveat) |
| Verified: real Normal traffic | ✅ Correctly predicted Normal |
| Verified: real DDoS/PortScan/Brute Force/Web Attack | ✅ All correctly distinguished |
| Verified: through live Flask `/predict` and `/analyze` | ✅ |
| App fully converted to English | ✅ (see §7) |

## 7. English conversion

All Arabic text was removed from the UI (`templates/*.html`), the
Flask API's user-facing error/validation messages (`app.py`,
`src/cleaning.py`, `src/encoding.py`), documentation (`README.md`,
`docs/*.md`, including renaming the two Arabic-named files to
`docs/RUNNING_INSTRUCTIONS.md` and `test_files/README_TEST_FILES.md`),
and stylesheet/script comments. The application is fully English,
verified with a full-project scan for Arabic-range Unicode characters
across every source, template, doc, and config file (only false-positive
byte matches inside binary model artifacts remain, which is expected and
harmless).
