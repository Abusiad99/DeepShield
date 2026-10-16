"""
evaluate.py
-----------
Evaluation of a trained DeepShield model on held-out data.

Used automatically at the end of `python -m src.train` (on the test
split, which the model never saw), and as a command:

    python -m src.evaluate                  # rebuild the SAME test split from
                                            # datasets/CIC-IDS-2017 and evaluate
                                            # the model currently in models/
    python -m src.evaluate --csv FILE.csv   # evaluate on any labelled flow CSV
                                            # (e.g. your own CICFlowMeter capture)

Reports (outputs/evaluation/):
    evaluation_report.json / evaluation_report.md
    per_class_metrics.csv, raw_label_detection.csv
    confusion_matrix.png, roc_curves.png, pr_curves.png

Metrics: accuracy, precision / recall / F1 (macro and weighted), per-class
report, confusion matrix, attack-vs-benign false-positive rate, false-
negative rate and detection rate, ROC-AUC and PR-AUC (binary and
one-vs-rest), per-original-label detection rate, "unseen" metrics on test
flows whose feature vector never occurs in training, inference latency
and memory. Weak classes are listed explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

from src import config

logger = logging.getLogger(__name__)

WEAK_F1 = 0.80


def peak_memory_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:
        return None


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, classes: List[str], threshold: float,
                    raw_labels: Optional[np.ndarray] = None, unseen_mask: Optional[np.ndarray] = None) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                                 confusion_matrix, f1_score, precision_score, recall_score,
                                 roc_auc_score)

    from src.artifacts import decide

    normal_idx = classes.index(config.NORMAL_CLASS)
    y_pred, p_attack = decide(probs, normal_idx, threshold)
    labels = list(range(len(classes)))

    def _multiclass(yt, yp):
        return {
            "rows": int(len(yt)),
            "accuracy": float(accuracy_score(yt, yp)),
            "precision_macro": float(precision_score(yt, yp, labels=labels, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(yt, yp, labels=labels, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
            "precision_weighted": float(precision_score(yt, yp, labels=labels, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(yt, yp, labels=labels, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0)),
        }

    def _binary(yt, pa, yp):
        is_attack = yt != normal_idx
        flagged = yp != normal_idx
        benign = ~is_attack
        out = {
            "attack_rows": int(is_attack.sum()),
            "benign_rows": int(benign.sum()),
            "false_positive_rate": float((flagged & benign).sum() / benign.sum()) if benign.any() else None,
            "false_negative_rate": float((~flagged & is_attack).sum() / is_attack.sum()) if is_attack.any() else None,
            "attack_detection_rate": float((flagged & is_attack).sum() / is_attack.sum()) if is_attack.any() else None,
            "roc_auc": None,
            "pr_auc": None,
        }
        if is_attack.any() and benign.any():
            out["roc_auc"] = float(roc_auc_score(is_attack, pa))
            out["pr_auc"] = float(average_precision_score(is_attack, pa))
        return out

    report = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    per_class = []
    for i, name in enumerate(classes):
        r = report[name]
        present = (y_true == i)
        auc = ap = None
        if present.any() and (~present).any():
            auc = float(roc_auc_score(present, probs[:, i]))
            ap = float(average_precision_score(present, probs[:, i]))
        per_class.append({"class": name, "precision": r["precision"], "recall": r["recall"],
                          "f1": r["f1-score"], "support": int(r["support"]),
                          "roc_auc_ovr": auc, "pr_auc_ovr": ap})

    result = {
        "decision_threshold": float(threshold),
        "multiclass": _multiclass(y_true, y_pred),
        "argmax_multiclass": _multiclass(y_true, np.argmax(probs, axis=1)),
        "attack_vs_benign": _binary(y_true, p_attack, y_pred),
        "per_class": per_class,
        "confusion_matrix": {"labels": classes,
                             "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
        "weak_classes": [
            {"class": c["class"], "f1": round(c["f1"], 4), "support": c["support"],
             "reason": "no test samples" if c["support"] == 0 else
                       ("few test samples (<50)" if c["support"] < 50 else f"F1 below {WEAK_F1}")}
            for c in per_class if c["support"] == 0 or c["support"] < 50 or c["f1"] < WEAK_F1
        ],
    }

    if raw_labels is not None:
        rows = []
        for raw in sorted(set(map(str, raw_labels))):
            m = raw_labels.astype(str) == raw
            target = classes.index(_map(raw))
            rows.append({
                "raw_label": raw, "mapped_class": classes[target], "rows": int(m.sum()),
                "flagged_as_attack": float((y_pred[m] != normal_idx).mean()),
                "correct_class": float((y_pred[m] == target).mean()),
            })
        result["raw_label_detection"] = rows

    if unseen_mask is not None and unseen_mask.any():
        result["unseen_rows"] = {
            "description": "test flows whose exact feature vector does not occur in the training split",
            "fraction_of_test": float(unseen_mask.mean()),
            "multiclass": _multiclass(y_true[unseen_mask], y_pred[unseen_mask]),
            "attack_vs_benign": _binary(y_true[unseen_mask], p_attack[unseen_mask], y_pred[unseen_mask]),
        }
    return result


def _map(raw):
    from src.encoding import map_single_label
    return map_single_label(raw)


def measure_latency(bundle, sample_windows: np.ndarray) -> dict:
    """Inference latency on already-built raw windows (single flow and batch)."""
    if len(sample_windows) == 0:
        return {}
    one = sample_windows[:1]
    bundle.predict_windows(one)  # warm-up
    t = time.perf_counter()
    for _ in range(20):
        bundle.predict_windows(one)
    single_ms = (time.perf_counter() - t) / 20 * 1000
    batch = sample_windows[: min(len(sample_windows), 4096)]
    t = time.perf_counter()
    bundle.predict_windows(batch)
    batch_s = time.perf_counter() - t
    return {
        "single_flow_ms": round(single_ms, 2),
        "batch_size": int(len(batch)),
        "batch_flows_per_second": round(len(batch) / batch_s, 1) if batch_s > 0 else None,
        "process_memory_mb": peak_memory_mb(),
    }


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
def write_reports(result: dict, out_dir: Optional[str] = None, title: str = "Test split",
                  probs: Optional[np.ndarray] = None, y_true: Optional[np.ndarray] = None,
                  classes: Optional[List[str]] = None) -> Dict[str, str]:
    out_dir = out_dir or config.EVALUATION_DIR
    os.makedirs(out_dir, exist_ok=True)
    paths = {}

    p = os.path.join(out_dir, "evaluation_report.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    paths["json"] = p

    p = os.path.join(out_dir, "per_class_metrics.csv")
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(result["per_class"][0].keys()))
        w.writeheader()
        w.writerows(result["per_class"])
    paths["per_class_csv"] = p

    if result.get("raw_label_detection"):
        p = os.path.join(out_dir, "raw_label_detection.csv")
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(result["raw_label_detection"][0].keys()))
            w.writeheader()
            w.writerows(result["raw_label_detection"])
        paths["raw_label_csv"] = p

    paths["markdown"] = _write_markdown(result, out_dir, title)
    if probs is not None and y_true is not None and classes is not None:
        paths.update(_plots(result, probs, y_true, classes, out_dir))
    return paths


def _fmt(v, pct=False):
    if v is None:
        return "n/a"
    return f"{v * 100:.2f} %" if pct else f"{v:.4f}"


def _write_markdown(r: dict, out_dir: str, title: str) -> str:
    mc, ab = r["multiclass"], r["attack_vs_benign"]
    lines = [
        f"# DeepShield evaluation — {title}",
        "",
        f"Generated: {r.get('generated_at', '')}  ",
        f"Model version: {r.get('model_version', '')}  ",
        f"Rows evaluated: {mc['rows']:,}  ",
        f"Attack decision threshold (calibrated on validation): {r['decision_threshold']:.4f}",
        "",
        "## Overall (multiclass, with the calibrated threshold)",
        "",
        "| Metric | Value |", "|---|---|",
        f"| Accuracy | {_fmt(mc['accuracy'])} |",
        f"| Macro F1 | {_fmt(mc['f1_macro'])} |",
        f"| Weighted F1 | {_fmt(mc['f1_weighted'])} |",
        f"| Macro precision / recall | {_fmt(mc['precision_macro'])} / {_fmt(mc['recall_macro'])} |",
        "",
        "## Attack vs benign",
        "",
        "| Metric | Value |", "|---|---|",
        f"| Attack detection rate (recall) | {_fmt(ab['attack_detection_rate'], True)} |",
        f"| False-positive rate (benign flagged) | {_fmt(ab['false_positive_rate'], True)} |",
        f"| False-negative rate (attacks missed) | {_fmt(ab['false_negative_rate'], True)} |",
        f"| ROC-AUC | {_fmt(ab['roc_auc'])} |",
        f"| PR-AUC | {_fmt(ab['pr_auc'])} |",
        "",
        "## Per class",
        "",
        "| Class | Precision | Recall | F1 | Support | ROC-AUC (OvR) |", "|---|---|---|---|---|---|",
    ]
    for c in r["per_class"]:
        lines.append(f"| {c['class']} | {_fmt(c['precision'])} | {_fmt(c['recall'])} | {_fmt(c['f1'])} "
                     f"| {c['support']:,} | {_fmt(c['roc_auc_ovr'])} |")
    lines += ["", "## Weak attack categories", ""]
    if r["weak_classes"]:
        lines += [f"- **{w['class']}** — F1 {w['f1']}, support {w['support']} ({w['reason']})" for w in r["weak_classes"]]
    else:
        lines.append(f"None (every class has F1 ≥ {WEAK_F1} and ≥ 50 test samples).")
    if r.get("raw_label_detection"):
        lines += ["", "## Detection by original CIC-IDS-2017 label", "",
                  "| Original label | Class | Rows | Flagged as attack | Correct class |", "|---|---|---|---|---|"]
        for d in r["raw_label_detection"]:
            lines.append(f"| {d['raw_label']} | {d['mapped_class']} | {d['rows']:,} | "
                         f"{_fmt(d['flagged_as_attack'], True)} | {_fmt(d['correct_class'], True)} |")
    if r.get("unseen_rows"):
        u = r["unseen_rows"]
        lines += ["", "## Leakage check: test flows never seen in training", "",
                  f"{u['fraction_of_test'] * 100:.1f} % of test flows have a feature vector that does not occur "
                  f"in the training split. Metrics on those flows only:", "",
                  f"- Accuracy {_fmt(u['multiclass']['accuracy'])}, macro F1 {_fmt(u['multiclass']['f1_macro'])}",
                  f"- Detection rate {_fmt(u['attack_vs_benign']['attack_detection_rate'], True)}, "
                  f"false-positive rate {_fmt(u['attack_vs_benign']['false_positive_rate'], True)}"]
    if r.get("latency"):
        lt = r["latency"]
        lines += ["", "## Inference performance", "",
                  f"- Single flow: {lt.get('single_flow_ms')} ms",
                  f"- Batch of {lt.get('batch_size')}: {lt.get('batch_flows_per_second')} flows/s",
                  f"- Process memory: {lt.get('process_memory_mb') or 'n/a'} MB"]
    lines += ["", "## Confusion matrix (rows = true, columns = predicted)", "",
              "| | " + " | ".join(r["confusion_matrix"]["labels"]) + " |",
              "|---" * (len(r["confusion_matrix"]["labels"]) + 1) + "|"]
    for name, row in zip(r["confusion_matrix"]["labels"], r["confusion_matrix"]["matrix"]):
        lines.append(f"| **{name}** | " + " | ".join(f"{v:,}" for v in row) + " |")
    path = os.path.join(out_dir, "evaluation_report.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _plots(r, probs, y_true, classes, out_dir) -> Dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    paths = {}
    cm = np.array(r["confusion_matrix"]["matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j]):,})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised, counts in brackets)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    paths["confusion_matrix"] = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(paths["confusion_matrix"])
    plt.close(fig)

    normal_idx = classes.index(config.NORMAL_CLASS)
    is_attack = y_true != normal_idx
    p_attack = 1 - probs[:, normal_idx]
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(8, 7))
        curves = [("Attack vs benign", is_attack, p_attack)] + [
            (c, y_true == i, probs[:, i]) for i, c in enumerate(classes)]
        for name, truth, score in curves:
            if truth.any() and (~truth).any():
                if kind == "roc":
                    x, y, _ = roc_curve(truth, score)
                else:
                    y, x, _ = precision_recall_curve(truth, score)
                ax.plot(x, y, label=name, linewidth=2.5 if name.startswith("Attack") else 1)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC curves (one-vs-rest)")
        else:
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title("Precision-recall curves (one-vs-rest)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        paths[f"{kind}_curves"] = os.path.join(out_dir, f"{kind}_curves.png")
        fig.savefig(paths[f"{kind}_curves"])
        plt.close(fig)
    return paths


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def evaluate_saved_model_on_test_split(data_dir: Optional[str] = None) -> dict:
    """Rebuilds the training run's test split from the dataset and evaluates the saved model."""
    from datetime import datetime, timezone

    from src import artifacts, pipeline
    from src.splitting import Block

    bundle = artifacts.load_bundle()
    split_info = bundle.manifest["training"]["split"]
    data = pipeline.load_training_data(data_dir=data_dir, skip_invalid=True,
                                       max_rows_per_class=bundle.manifest["training"].get("max_rows_per_class"),
                                       seed=bundle.manifest["training"]["seed"], progress=print)
    names = [s.name for s in data.segments]
    expected = split_info["segments"]
    if names != [s["name"] for s in expected] or [len(s.labels) for s in data.segments] != [s["rows"] for s in expected]:
        raise SystemExit(
            "The dataset in the dataset folder is not identical to the one this model was trained on "
            "(file names or row counts differ), so its test split cannot be rebuilt. "
            "Use `python -m src.evaluate --csv <labelled file>` instead."
        )
    blocks = [Block(*b) for b in split_info["blocks"]["test"]]
    feat_index = [data.feature_names.index(f) for f in bundle.feature_names]
    seg_X = [s.X[:, feat_index] for s in data.segments]
    classes = bundle.classes
    seg_y = [np.array([classes.index(c) for c in s.labels]) for s in data.segments]
    seg_raw = [s.raw_labels for s in data.segments]
    from src.sequence_builder import WindowedSplit
    test = WindowedSplit(seg_X, seg_y, blocks, bundle.timesteps, seg_raw)
    probs = np.concatenate([bundle.predict_windows(w) for w in test.iter_batches(config.INFERENCE_BATCH_SIZE)])
    result = compute_metrics(test.y, probs, classes, bundle.attack_threshold, test.raw)
    result["latency"] = measure_latency(bundle, test.windows(np.arange(min(len(test), 4096))))
    result["model_version"] = bundle.version
    result["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    paths = write_reports(result, title="Test split (re-evaluated)", probs=probs, y_true=test.y, classes=classes)
    print(open(paths["markdown"], encoding="utf-8").read())
    print(f"Reports written to {os.path.dirname(paths['json'])}")
    return result


def evaluate_csv(path: str) -> dict:
    """Evaluates the saved model on any labelled flow CSV (all rows, file order)."""
    from datetime import datetime, timezone

    from src import artifacts, pipeline

    bundle = artifacts.load_bundle()
    run = pipeline.run_inference(path, bundle)
    if run["labels"] is None:
        raise SystemExit("The CSV has no 'Label' column, so it cannot be used for evaluation.")
    classes = bundle.classes
    y = np.array([classes.index(c) for c in run["labels"]])
    result = compute_metrics(y, run["probs"], classes, bundle.attack_threshold, run["raw_labels"])
    result["model_version"] = bundle.version
    result["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result["source_file"] = os.path.basename(path)
    result["feature_compatibility"] = run["details"]
    out = os.path.join(config.EVALUATION_DIR, "csv_" + os.path.splitext(os.path.basename(path))[0])
    paths = write_reports(result, out, title=f"File {os.path.basename(path)}", probs=run["probs"],
                          y_true=y, classes=classes)
    print(open(paths["markdown"], encoding="utf-8").read())
    print(f"Reports written to {out}")
    return result


def main(argv=None):
    from src.logging_config import setup_logging

    parser = argparse.ArgumentParser(description="Evaluate the trained DeepShield model.")
    parser.add_argument("--csv", help="labelled flow CSV to evaluate on (instead of the test split)")
    parser.add_argument("--data-dir", help="dataset folder (default: datasets/CIC-IDS-2017)")
    args = parser.parse_args(argv)
    setup_logging()
    from src.artifacts import ArtifactError
    try:
        if args.csv:
            evaluate_csv(args.csv)
        else:
            evaluate_saved_model_on_test_split(args.data_dir)
    except ArtifactError as exc:
        print(f"ERROR: {exc}\n{exc.hint}")
        sys.exit(1)


if __name__ == "__main__":
    main()
