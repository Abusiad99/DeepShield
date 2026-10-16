"""
train.py
--------
Trains DeepShield on the REAL CIC-IDS-2017 dataset and saves everything
needed to run the trained model anywhere.

    python -m src.train                              # full dataset
    python -m src.train --max-rows-per-class 200000  # smaller / faster run
    python -m src.train --epochs 5                   # quick run

Steps (all printed as they happen):
    1. locate + validate every CSV under datasets/CIC-IDS-2017 (sub-folders ok)
    2. clean (Inf/NaN, duplicates; amounts reported per file)
    3. leakage-resistant block split per capture file (train/val/test)
    4. fit preprocessing on the training split only
    5. train the LSTM (class-capped epochs + capped class weights, early
       stopping on validation loss, best checkpoint, resumable)
    6. calibrate the attack threshold on the validation split
    7. evaluate on the untouched test split -> outputs/evaluation/
    8. save model + weights + preprocessing + manifest + probe to models/
       (atomically, then reloaded and verified)

An interrupted run resumes from the last finished epoch when the same
command is started again (models/checkpoints/, git-ignored).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone

import numpy as np

from src import config
from src.cleaning import DatasetNotFoundError

logger = logging.getLogger(__name__)


def _say(msg=""):
    print(msg, flush=True)


def _banner(title):
    _say("\n" + "=" * 72)
    _say(f"  {title}")
    _say("=" * 72)


def compute_class_weights(y: np.ndarray, num_classes: int, cap_per_class: int, max_weight: float) -> dict:
    """
    Weights for the class-capped epoch sample: n_effective / (k * n_c),
    clipped to [1/max_weight, max_weight]. Classes absent from training get 0.
    """
    counts = np.bincount(y, minlength=num_classes).astype(float)
    eff = np.minimum(counts, cap_per_class) if cap_per_class else counts
    present = eff > 0
    weights = {}
    total, k = eff[present].sum(), present.sum()
    for c in range(num_classes):
        if eff[c] == 0:
            weights[c] = 0.0
        else:
            weights[c] = float(np.clip(total / (k * eff[c]), 1.0 / max_weight, max_weight))
    return weights


def calibrate_threshold(probs: np.ndarray, y: np.ndarray, normal_idx: int, target_fpr: float) -> dict:
    """
    Lowest attack threshold whose false-positive rate on BENIGN validation
    flows is <= target_fpr (never below 0.5 -> a flow is only called an
    attack when attack classes together are at least as likely as Normal,
    unless validation shows a stricter value is needed).
    """
    p_attack = 1.0 - probs[:, normal_idx]
    benign = y == normal_idx
    attack = ~benign
    if benign.any():
        thr = float(np.quantile(p_attack[benign], 1.0 - target_fpr))
    else:
        thr = 0.5
    thr = float(np.clip(max(thr, 0.5), 0.5, 0.999))
    info = {
        "attack_threshold": thr,
        "target_fpr": target_fpr,
        "validation_fpr": float((p_attack[benign] >= thr).mean()) if benign.any() else None,
        "validation_detection_rate": float((p_attack[attack] >= thr).mean()) if attack.any() else None,
        "method": f"lowest threshold >= 0.5 with benign false-positive rate <= {target_fpr:.2%} on the validation split",
    }
    return info


def _fingerprint(data, args) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([[s.name, len(s.labels)] for s in data.segments]).encode())
    h.update(json.dumps(data.feature_names).encode())
    h.update(json.dumps({k: getattr(config, k) for k in (
        "TIMESTEPS", "SPLIT_BLOCK_ROWS", "VAL_SIZE", "TEST_SIZE", "LSTM_UNITS", "DROPOUT_RATE",
        "L2_REGULARIZATION", "LEARNING_RATE", "BATCH_SIZE", "EPOCH_WINDOWS_PER_CLASS")}).encode())
    h.update(json.dumps([args.max_rows_per_class, args.seed]).encode())
    return h.hexdigest()[:16]


def save_training_history(history_csv: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.exists(history_csv):
        return
    with open(history_csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return
    shutil.copyfile(history_csv, config.TRAINING_HISTORY_CSV_PATH)
    epochs = [int(r["epoch"]) + 1 for r in rows]
    for metric, path, title in (("accuracy", config.TRAINING_ACCURACY_PLOT_PATH, "Accuracy"),
                                ("loss", config.TRAINING_LOSS_PLOT_PATH, "Loss")):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, [float(r[metric]) for r in rows], marker="o", label=f"Train {metric}")
        if f"val_{metric}" in rows[0]:
            ax.plot(epochs, [float(r[f"val_{metric}"]) for r in rows], marker="o", label=f"Validation {metric}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_title(f"DeepShield LSTM — training {metric}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def export_sample_files(prep, data, max_rows=300):
    """Small CSVs of REAL held-out test rows per class (outputs/samples/, git-ignored) for UI demos."""
    import pandas as pd

    os.makedirs(config.SAMPLES_DIR, exist_ok=True)
    written = []
    for cls in prep.classes:
        for b in prep.split["test"]:
            seg = data.segments[b.segment]
            labels = seg.labels[b.start:b.end]
            hits = np.flatnonzero(labels == cls)
            if len(hits) == 0:
                continue
            start = b.start + max(0, hits[0] - config.TIMESTEPS)
            end = min(b.end, start + max_rows)
            df = pd.DataFrame(seg.X[start:end], columns=data.feature_names)
            df["Label"] = seg.raw_labels[start:end]
            path = os.path.join(config.SAMPLES_DIR, f"heldout_{cls.replace(' ', '_')}.csv")
            df.to_csv(path, index=False)
            written.append(path)
            break
    return written


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train DeepShield on the real CIC-IDS-2017 CSV files.")
    p.add_argument("--data-dir", help="dataset folder (default: datasets/CIC-IDS-2017, or DATA_DIR in .env)")
    p.add_argument("--max-rows-per-class", type=int, default=None, metavar="N",
                   help="keep about N rows per class (smaller, faster run; default: all rows)")
    p.add_argument("--epochs", type=int, default=None, help=f"max epochs (default {config.EPOCHS})")
    p.add_argument("--batch-size", type=int, default=None, help=f"batch size (default {config.BATCH_SIZE})")
    p.add_argument("--seed", type=int, default=None, help=f"random seed (default {config.RANDOM_STATE})")
    p.add_argument("--skip-invalid", action="store_true",
                   help="train on the valid CSV files even if some files fail validation")
    p.add_argument("--fresh", action="store_true", help="ignore any interrupted run and start from epoch 1")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.seed = config.RANDOM_STATE if args.seed is None else args.seed
    epochs = args.epochs or config.EPOCHS
    batch_size = args.batch_size or config.BATCH_SIZE
    started = time.time()

    import keras
    import tensorflow as tf

    from src import artifacts, evaluate, pipeline
    from src.model import architecture_config, build_lstm_model, get_callbacks
    from src.sequence_builder import make_keras_dataset

    keras.utils.set_random_seed(args.seed)
    tf.get_logger().setLevel("ERROR")  # hide tf.function retracing chatter
    gpus = tf.config.list_physical_devices("GPU")
    _banner("DeepShield training — real CIC-IDS-2017 data")
    _say(f"TensorFlow {tf.__version__} / Keras {keras.__version__}; "
         f"device: {'GPU x' + str(len(gpus)) if gpus else 'CPU'}")

    _banner("1-2. Locate, validate and clean the dataset")
    data = pipeline.load_training_data(args.data_dir, skip_invalid=args.skip_invalid,
                                       max_rows_per_class=args.max_rows_per_class, seed=args.seed)
    class_counts = data.class_counts()
    _say(f"Rows after cleaning: {data.total_rows:,}   features available: {len(data.feature_names)}")
    _say(f"Rows per class: {class_counts}")
    missing_classes = [c for c in config.TARGET_CLASSES if class_counts.get(c, 0) == 0]
    if missing_classes:
        _say(f"WARNING: no rows for class(es) {missing_classes} -- the model cannot learn them.")
    if class_counts.get(config.NORMAL_CLASS, 0) == 0:
        raise DatasetNotFoundError("The dataset contains no BENIGN rows; DeepShield needs normal traffic to train.")

    _banner("3-4. Leakage-resistant split and preprocessing (fitted on training data only)")
    prep = pipeline.prepare_training_data(data, seed=args.seed)
    if len(prep.train) == 0 or len(prep.val) == 0 or len(prep.test) == 0:
        raise DatasetNotFoundError("Not enough data to build train/validation/test splits.")
    num_classes = len(prep.classes)
    num_features = len(prep.preprocessor.features)
    normal_idx = prep.classes.index(config.NORMAL_CLASS)

    _banner("5. Train the LSTM")
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    fingerprint = _fingerprint(data, args)
    fp_path = os.path.join(config.CHECKPOINT_DIR, "run_fingerprint.txt")
    backup_dir = os.path.join(config.CHECKPOINT_DIR, "backup")
    history_csv = os.path.join(config.CHECKPOINT_DIR, "history.csv")
    previous = open(fp_path).read().strip() if os.path.exists(fp_path) else None
    if args.fresh or previous != fingerprint:
        if os.path.exists(backup_dir) and not args.fresh:
            _say("An interrupted run with a different dataset/configuration was found; starting fresh.")
        shutil.rmtree(config.CHECKPOINT_DIR, ignore_errors=True)
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        with open(fp_path, "w") as fh:
            fh.write(fingerprint)
    elif os.path.exists(backup_dir):
        _say("Resuming the interrupted training run from its last finished epoch "
             "(use --fresh to start over).")

    class_weights = compute_class_weights(prep.train.y, num_classes, config.EPOCH_WINDOWS_PER_CLASS,
                                          config.MAX_CLASS_WEIGHT)
    _say(f"Class weights: { {prep.classes[k]: round(v, 3) for k, v in class_weights.items()} }")
    train_ds = make_keras_dataset(prep.train, batch_size, cap_per_class=config.EPOCH_WINDOWS_PER_CLASS,
                                  class_weights=class_weights, seed=args.seed)
    val_monitor = make_keras_dataset(prep.val, batch_size * 2, cap_per_class=max(10000, config.EPOCH_WINDOWS_PER_CLASS // 3),
                                     seed=args.seed + 1, shuffle=False, resample_each_epoch=False)
    _say(f"Windows: train {len(prep.train):,}, validation {len(prep.val):,}, test {len(prep.test):,} "
         f"(each epoch: {len(train_ds.positions):,} class-capped training windows)")

    model = build_lstm_model(config.TIMESTEPS, num_features, num_classes)
    model.summary(print_fn=_say)
    best_path = os.path.join(config.CHECKPOINT_DIR, "best.keras")
    callbacks = get_callbacks(best_path, backup_dir, history_csv)
    verbose = 1 if sys.stdout.isatty() else 2
    history = model.fit(train_ds, validation_data=val_monitor, epochs=epochs, callbacks=callbacks,
                        verbose=verbose)
    epochs_run = len(history.history.get("loss", []))
    if os.path.exists(best_path):
        best = keras.models.load_model(best_path)
        model.set_weights(best.get_weights())
    save_training_history(history_csv)

    _banner("6. Calibrate the attack threshold on the validation split")
    val_probs = np.concatenate([model.predict(w, batch_size=config.INFERENCE_BATCH_SIZE, verbose=0)
                                for w in prep.val.iter_batches(16384)])
    decision = calibrate_threshold(val_probs, prep.val.y, normal_idx, config.TARGET_FPR)
    _say(f"Attack threshold {decision['attack_threshold']:.4f}: validation false-positive rate "
         f"{(decision['validation_fpr'] or 0) * 100:.2f} %, detection rate "
         f"{(decision['validation_detection_rate'] or 0) * 100:.2f} %")

    _banner("7. Evaluate on the held-out test split")
    test_probs = np.concatenate([model.predict(w, batch_size=config.INFERENCE_BATCH_SIZE, verbose=0)
                                 for w in prep.test.iter_batches(16384)])
    result = evaluate.compute_metrics(prep.test.y, test_probs, prep.classes, decision["attack_threshold"],
                                      prep.test.raw, prep.test_unseen_mask)

    _banner("8. Save the trained model and all artifacts")
    version = artifacts.new_model_version()
    manifest = {
        "model_version": version,
        "created_at": artifacts.utc_now(),
        "framework": artifacts.framework_versions(),
        "architecture": architecture_config(config.TIMESTEPS, num_features, num_classes),
        "classes": prep.classes,
        "normal_class": config.NORMAL_CLASS,
        "label_map": config.LABEL_MAP,
        "default_label": config.DEFAULT_LABEL,
        "decision": decision,
        "features": {
            "input_features": prep.preprocessor.input_features,
            "model_features": prep.preprocessor.features,
            "dropped_constant": prep.preprocessor.dropped_constant,
            "excluded": config.EXCLUDED_FEATURES,
            "units": "CICFlowMeter conventions: durations/IAT in microseconds, lengths in bytes, rates per second",
        },
        "training": {
            "seed": args.seed,
            "epochs_max": epochs,
            "epochs_run": epochs_run,
            "batch_size": batch_size,
            "epoch_windows_per_class": config.EPOCH_WINDOWS_PER_CLASS,
            "class_weights": {prep.classes[k]: v for k, v in class_weights.items()},
            "max_rows_per_class": args.max_rows_per_class,
            "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
            "duration_seconds": None,
            "data": {
                "folder": os.path.basename(os.path.normpath(args.data_dir or config.DATA_DIR)),
                "files": [s.name for s in data.segments],
                "missing_official_files": data.missing_official_files,
                "skipped_files": list(data.skipped),
                "total_rows": data.total_rows,
                "class_counts": class_counts,
                "raw_label_counts": data.raw_label_counts(),
                "cleaning": [{"file": os.path.basename(r.path), "rows_read": r.rows_read,
                              "removed_nan_or_infinity": r.rows_nan_or_inf,
                              "removed_duplicates": r.rows_duplicate, "kept": r.rows_kept}
                             for r in data.reports],
            },
            "split": {
                "method": "contiguous blocks per capture file, stratified by rarest class in block",
                "block_rows": config.SPLIT_BLOCK_ROWS, "val_size": config.VAL_SIZE,
                "test_size": config.TEST_SIZE,
                "rows_per_split": prep.split_summary,
                "segments": [{"name": s.name, "rows": int(len(s.labels))} for s in data.segments],
                "blocks": {k: [[b.segment, b.start, b.end] for b in v] for k, v in prep.split.items()},
            },
        },
        "metrics": {
            "test_accuracy": result["multiclass"]["accuracy"],
            "test_f1_macro": result["multiclass"]["f1_macro"],
            "test_f1_weighted": result["multiclass"]["f1_weighted"],
            "test_attack_detection_rate": result["attack_vs_benign"]["attack_detection_rate"],
            "test_false_positive_rate": result["attack_vs_benign"]["false_positive_rate"],
            "test_roc_auc": result["attack_vs_benign"]["roc_auc"],
            "weak_classes": [w["class"] for w in result["weak_classes"]],
        },
    }
    manifest["training"]["duration_seconds"] = round(time.time() - started, 1)
    saved = artifacts.save_bundle(model, prep.preprocessor, manifest)

    bundle = artifacts.load_bundle()   # exactly what the app will do on start-up
    result["latency"] = evaluate.measure_latency(bundle, prep.raw_test_windows_sample)
    result["model_version"] = version
    result["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result["split_rows"] = prep.split_summary
    reports = evaluate.write_reports(result, title="Held-out test split", probs=test_probs,
                                     y_true=prep.test.y, classes=prep.classes)
    shutil.copyfile(reports["markdown"], config.METRICS_REPORT_PATH)
    if "confusion_matrix" in reports:
        shutil.copyfile(reports["confusion_matrix"], config.CONFUSION_MATRIX_PATH)
        shutil.copyfile(reports["roc_curves"], config.ROC_CURVE_PATH)
        shutil.copyfile(reports["pr_curves"], config.PRECISION_RECALL_CURVE_PATH)
    samples = export_sample_files(prep, data)
    shutil.rmtree(config.CHECKPOINT_DIR, ignore_errors=True)  # run finished; nothing to resume

    _banner("TRAINING SUCCEEDED")
    mc, ab = result["multiclass"], result["attack_vs_benign"]
    _say(f"Model version:          {version}")
    _say(f"Test accuracy:          {mc['accuracy']:.4f}   macro F1 {mc['f1_macro']:.4f}   weighted F1 {mc['f1_weighted']:.4f}")
    _say(f"Attack detection rate:  {(ab['attack_detection_rate'] or 0) * 100:.2f} %   "
         f"false-positive rate {(ab['false_positive_rate'] or 0) * 100:.2f} %")
    if result["weak_classes"]:
        _say("Weak classes:           " + ", ".join(f"{w['class']} ({w['reason']})" for w in result["weak_classes"]))
    _say("\nSaved model artifacts (commit these to Git to share the trained model):")
    total = 0
    for name, path in saved.items():
        size = os.path.getsize(path)
        total += size
        _say(f"  {path}  ({size / 1e6:.2f} MB)")
    if max(os.path.getsize(p) for p in saved.values()) > config.LFS_RECOMMENDED_MB * 1e6:
        _say(f"NOTE: a model file is larger than {config.LFS_RECOMMENDED_MB} MB - enable Git LFS "
             f"before pushing (scripts\\enable_git_lfs.ps1).")
    _say("\nEvaluation reports:")
    for path in reports.values():
        _say(f"  {path}")
    if samples:
        _say(f"\nReal held-out sample CSVs for trying the web UI: {config.SAMPLES_DIR}")
    _say(f"\nTotal time: {(time.time() - started) / 60:.1f} min. Start the app with:  python app.py")
    return 0


if __name__ == "__main__":
    from src.artifacts import ArtifactError
    from src.dataset import DatasetValidationError
    from src.logging_config import setup_logging

    setup_logging()
    try:
        sys.exit(main())
    except (DatasetNotFoundError, DatasetValidationError) as e:
        print(str(e))
        print("\nTRAINING FAILED - nothing in models/ was changed.")
        sys.exit(1)
    except ArtifactError as e:
        print(f"\nTRAINING FAILED while saving/verifying the model: {e}\n{e.hint}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nTraining interrupted. Run the same command again to resume from the last finished epoch.")
        sys.exit(130)
