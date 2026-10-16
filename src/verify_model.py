"""
Verify the trained model in models/ WITHOUT the dataset (read-only).

    python -m src.verify_model                 # checks ./models
    python -m src.verify_model --models-dir D:\\other\\models

Runs exactly the checks the web app runs at start-up (all 5 files present,
no Git LFS pointers, SHA-256 checksums, manifest format, shapes, framework
versions, consistency probe) and then scores a few synthetic windows to
prove the model can predict. It never reads datasets/ and never writes
anything. Exit code 0 = ready, 1 = not usable (the reason is printed).

Use it before committing models/ and again on a fresh clone of your
GitHub repository.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify the trained DeepShield model (no dataset needed).")
    parser.add_argument("--models-dir", default=None, help="folder with the model files (default: models/)")
    args = parser.parse_args(argv)

    import numpy as np

    from src import artifacts, config

    models_dir = os.path.abspath(args.models_dir or config.MODELS_DIR)
    print(f"Checking trained model in: {models_dir}")
    for name in config.ARTIFACT_FILES:
        path = os.path.join(models_dir, name)
        size = f"{os.path.getsize(path) / 1e6:8.2f} MB" if os.path.exists(path) else "   MISSING"
        print(f"  {size}  {name}")

    try:
        bundle = artifacts.load_bundle(models_dir, verify_probe=True)
    except artifacts.ArtifactError as exc:
        print(f"\nMODEL NOT USABLE ({type(exc).__name__}): {exc}")
        if getattr(exc, "hint", None):
            print(f"How to fix: {exc.hint}")
        return 1

    status = bundle.status()
    # Smoke prediction on fixed synthetic inputs (only proves the model runs).
    rng = np.random.default_rng(0)
    n_model_features = int(bundle.model.input_shape[-1])
    windows = rng.normal(size=(4, bundle.timesteps, n_model_features)).astype("float32")
    probs = bundle.predict_preprocessed(windows)
    ok_probs = bool(np.all(np.isfinite(probs)) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-3))

    print("\nChecks passed: files present, not Git LFS pointers, SHA-256 checksums, manifest,")
    print("               shapes, consistency probe (same outputs as at training time).")
    print(f"Model version:     {status['model_version']}  (created {status['created_at']})")
    print(f"Classes:           {', '.join(status['classes'])}")
    print(f"Input:             {status['timesteps']} flows x {len(bundle.feature_names)} flow features "
          f"({n_model_features} used by the network after removing constant features)")
    print(f"Attack threshold:  {status['attack_threshold']:.4f}")
    fw = status.get("trained_with") or {}
    if fw:
        print("Trained with:      " + ", ".join(f"{k} {v}" for k, v in fw.items()))
    for warning in (status.get("load_info") or {}).get("warnings", []) or []:
        print(f"Warning:           {warning}")
    print(f"Test prediction:   {'OK' if ok_probs else 'INVALID OUTPUT'}")
    if not ok_probs:
        return 1
    print("\nMODEL READY - the dataset is not needed to run DeepShield.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
