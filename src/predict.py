"""
predict.py
----------
Inference with the trained model saved in models/.

* get_bundle(): loads and VERIFIES the trained artifacts once (thread-
  safe) and re-checks automatically when models/ changes (e.g. after
  `python -m src.train` finished while the app was running). If no valid
  trained model is available it raises an ArtifactError explaining why;
  it never falls back to an untrained model.
* predict_from_csv(): every row (flow) of the file is scored in capture
  order with the calibrated attack threshold, and summarised:

    predicted_class  most frequent attack class if at least
                     FILE_ATTACK_FRACTION of the flows are attacks,
                     otherwise "Normal"
    risk_score       100 x mean attack probability of the most suspicious
                     RISK_TOP_FRACTION of flows (at least one flow)
    should_alert     risk_score > RISK_ALERT_THRESHOLD
    confidence       mean probability of predicted_class over the flows
                     assigned to it
    window_summary   per-class flow counts, attack flow count/fraction
    reliability      "full" or "degraded" (features had to be imputed)
    labelled_evaluation  accuracy etc. if the file has a Label column

Command line:
    python -m src.predict path/to/flows.csv
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

import numpy as np

from src import config, pipeline
from src.artifacts import ArtifactError, ModelBundle, load_bundle

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_bundle: Optional[ModelBundle] = None
_last_error: Optional[ArtifactError] = None
_signature = None


class ModelUnavailableError(ArtifactError):
    """Raised for predictions while no verified trained model is available."""


def _artifact_signature():
    sig = []
    for name in config.ARTIFACT_FILES:
        p = os.path.join(config.MODELS_DIR, name)
        sig.append((name, os.path.getmtime(p), os.path.getsize(p)) if os.path.exists(p) else (name, None, None))
    return tuple(sig)


def get_bundle(force_reload: bool = False) -> ModelBundle:
    """Returns the verified trained model; raises ArtifactError (with a .hint) if unavailable."""
    global _bundle, _last_error, _signature
    sig = _artifact_signature()
    with _lock:
        if force_reload or sig != _signature:
            _signature = sig
            try:
                _bundle = load_bundle()
                _last_error = None
            except ArtifactError as exc:
                _bundle, _last_error = None, exc
                logger.warning(f"Trained model unavailable: {exc}")
        if _bundle is None:
            raise _last_error or ModelUnavailableError("Trained model unavailable.")
        return _bundle


def model_status() -> dict:
    """JSON-friendly status for the UI / API: ready, not_trained, incomplete, corrupted, ..."""
    try:
        return get_bundle().status()
    except ArtifactError as exc:
        return exc.to_dict()


def reset_cached_artifacts() -> None:
    global _bundle, _last_error, _signature
    with _lock:
        _bundle, _last_error, _signature = None, None, None


def compute_risk_score(p_attack: np.ndarray) -> float:
    """100 x mean attack probability of the most suspicious RISK_TOP_FRACTION of flows."""
    p = np.sort(np.asarray(p_attack, dtype=float))[::-1]
    k = max(1, int(np.ceil(len(p) * config.RISK_TOP_FRACTION)))
    return round(float(p[:k].mean()) * 100, 2)


def summarize(probs: np.ndarray, bundle: ModelBundle) -> dict:
    classes = bundle.classes
    normal_idx = classes.index(config.NORMAL_CLASS)
    cls, p_attack = bundle.decide(probs)
    counts = np.bincount(cls, minlength=len(classes))
    n = len(cls)
    attack_flows = int(n - counts[normal_idx])
    attack_fraction = attack_flows / n if n else 0.0

    if attack_flows and attack_fraction >= config.FILE_ATTACK_FRACTION:
        attack_counts = counts.copy()
        attack_counts[normal_idx] = -1
        verdict_idx = int(np.argmax(attack_counts))
    else:
        verdict_idx = normal_idx
    members = cls == verdict_idx
    confidence = float(probs[members, verdict_idx].mean()) if members.any() else float(probs[:, verdict_idx].mean())
    risk = compute_risk_score(p_attack)
    top = np.argsort(-p_attack)[:5]
    return {
        "predicted_class": classes[verdict_idx],
        "confidence": round(confidence, 4),
        "risk_score": risk,
        "should_alert": bool(risk > config.RISK_ALERT_THRESHOLD),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs.mean(axis=0))},
        "window_summary": {
            "windows_analyzed": n,
            "class_counts": {c: int(v) for c, v in zip(classes, counts)},
            "attack_windows": attack_flows,
            "attack_fraction": round(attack_fraction, 4),
            "most_suspicious_rows": [{"row": int(i) + 1, "attack_probability": round(float(p_attack[i]), 4),
                                      "predicted": classes[cls[i]]} for i in top],
        },
        "_per_flow_classes": cls,
    }


def labelled_evaluation(labels: np.ndarray, flow_classes: np.ndarray, bundle: ModelBundle) -> dict:
    classes = bundle.classes
    normal_idx = classes.index(config.NORMAL_CLASS)
    y = np.array([classes.index(c) for c in labels])
    is_attack, flagged = y != normal_idx, flow_classes != normal_idx
    return {
        "rows": int(len(y)),
        "accuracy": round(float((y == flow_classes).mean()), 4),
        "attack_rows": int(is_attack.sum()),
        "attack_detection_rate": round(float(flagged[is_attack].mean()), 4) if is_attack.any() else None,
        "false_positive_rate": round(float(flagged[~is_attack].mean()), 4) if (~is_attack).any() else None,
        "true_class_counts": {c: int((y == i).sum()) for i, c in enumerate(classes) if (y == i).any()},
        "note": "computed from the file's own Label column",
    }


def predict_from_csv(csv_path: str) -> dict:
    bundle = get_bundle()
    run = pipeline.run_inference(csv_path, bundle)
    result = summarize(run["probs"], bundle)
    flow_classes = result.pop("_per_flow_classes")
    details = run["details"]
    result["csv_compatibility"] = details
    result["reliability"] = details["reliability"]
    result["warnings"] = []
    if details["missing_columns"]:
        result["warnings"].append(
            f"{len(details['missing_columns'])} of the model's features are missing from this file and were "
            f"filled with training medians ({', '.join(details['missing_columns'][:5])}"
            f"{', ...' if len(details['missing_columns']) > 5 else ''}); treat this result with caution.")
    if details["imputed_cells"]:
        result["warnings"].append(
            f"{details['imputed_cells']} empty/invalid/Infinity value(s) "
            f"({details['imputed_cell_fraction'] * 100:.2f} % of the values) were replaced with training medians.")
    if details.get("drift_warning"):
        result["warnings"].append(
            f"{details['out_of_range_fraction'] * 100:.0f} % of the feature values are outside the range seen "
            f"in training; the traffic may differ from CIC-IDS-2017 (e.g. different flow extractor).")
    if run["labels"] is not None:
        result["labelled_evaluation"] = labelled_evaluation(run["labels"], flow_classes, bundle)
    result["model"] = {"version": bundle.version, "attack_threshold": round(bundle.attack_threshold, 4)}
    return result


if __name__ == "__main__":
    import json
    import sys

    from src.logging_config import setup_logging

    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <path_to_csv>")
        sys.exit(1)
    setup_logging()
    try:
        print(json.dumps(predict_from_csv(sys.argv[1]), indent=2))
    except ArtifactError as exc:
        print(f"ERROR: {exc}\n{exc.hint}")
        sys.exit(1)
