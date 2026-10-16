# models/ — the trained DeepShield model

These files are the model trained on the real CIC-IDS-2017 dataset. They
are committed to Git so anyone who clones the repository can run
DeepShield **without the dataset and without retraining**. (In a fresh
copy of the source code without them, the app says "No trained model is
available" until `python -m src.train` is run.)

The five files always belong together (one training run):

| File | Contents |
|---|---|
| `model.keras` | The complete trained LSTM (architecture + learned weights), Keras 3 format |
| `model.weights.h5` | The learned weights alone — fallback if `model.keras` cannot be deserialised by another Keras version |
| `preprocessing.json` | Exact input feature order, training medians, clip bounds, log/standardisation parameters (plain JSON, no pickles) |
| `model_manifest.json` | Model version, framework versions, class list, label mapping, calibrated attack threshold, architecture, training configuration, dataset summary (file names, row counts, cleaning report), split blocks, test metrics, and the SHA-256 of every other file |
| `consistency_probe.npz` | Fixed probe inputs and the probabilities the model produced for them when it was saved |

Check them at any time (no dataset needed):

```powershell
.\venv\Scripts\python.exe -m src.verify_model
```

On every start the app runs the same checks (files present, not Git LFS
pointers, checksums, versions, shapes, consistency probe) and explains
exactly what is wrong if anything fails.

**Do not edit these files by hand, and do not let Git change their line
endings** — the checksums would no longer match. `.gitattributes` contains
`models/** -text` for this reason. Size: about 1–2 MB in total, so Git LFS
is not needed (see `docs/MODEL_ARTIFACTS.md` if a retrained model ever
exceeds 50 MB).

To replace the model: `python -m src.train` (writes all five files
atomically), then commit all five together.

Not committed: `models/checkpoints/` (resume state during training,
deleted after a successful run), `models/.staging-*`, and any `*.joblib` /
`*.pkl` files of the old pre-2026 model format (the code never loads them).
