# outputs/ — training and evaluation results

Written by `python -m src.train` (from the held-out
test split, which the model never saw during training or threshold
calibration):

| File | Contents |
|---|---|
| `evaluation/evaluation_report.md` / `.json` | accuracy, macro / weighted precision-recall-F1, per-class report, confusion matrix, attack-vs-benign false-positive / false-negative / detection rate, ROC-AUC, PR-AUC, detection rate per original CIC-IDS-2017 label, weak classes, metrics on test flows never seen in training, inference latency and memory |
| `evaluation/per_class_metrics.csv`, `evaluation/raw_label_detection.csv` | the same tables as CSV |
| `evaluation/confusion_matrix.png`, `roc_curves.png`, `pr_curves.png` | plots |
| `metrics_report.txt` | copy of the Markdown report (shown by the dashboard) |
| `training_accuracy.png`, `training_loss.png`, `history.csv` | per-epoch training curves |
| `samples/heldout_<class>.csv` | small CSVs of REAL held-out test flows per class, for trying the web UI |

`python -m src.evaluate` re-creates the evaluation; `python -m src.evaluate --csv FILE`
evaluates any labelled flow CSV into `evaluation/csv_<name>/`.

Committed to Git (they document the shipped model and contain only
aggregate metrics, no traffic records): `metrics_report.txt`, `history.csv`,
`training_accuracy.png`, `training_loss.png` and everything in
`evaluation/` (`.md`, `.json`, `.csv`, `.png`).

Not committed: `samples/` (rows copied from the CIC-IDS-2017 test split —
dataset content) and the duplicate top-level plot copies
(`confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`,
identical to those in `evaluation/`).
