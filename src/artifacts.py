"""
artifacts.py
------------
Saving, distributing and loading the trained DeepShield model.

A trained model is a SET of files in models/ that always belong together:

    model.keras            full Keras model (architecture + learned weights)
    model.weights.h5       the learned weights alone (rebuild fallback)
    preprocessing.json     feature order, imputation medians, clip bounds,
                           log/standardisation parameters (plain JSON)
    consistency_probe.npz  fixed probe inputs + the probabilities the model
                           produced for them right after training
    model_manifest.json    version, framework versions, classes, label map,
                           decision threshold, architecture, training
                           configuration, data summary, test metrics and
                           the SHA-256 of every file above

Saving is atomic: files are written to a staging folder and only moved
into models/ after everything succeeded, so an interrupted training run
can never leave a mix of old and new files.

Loading (load_bundle) refuses to run with anything it cannot verify and
says exactly why: missing files, checksum mismatch (corrupted / partially
downloaded, e.g. a Git LFS pointer instead of the file), incompatible
framework versions or shapes, or probe predictions that differ from the
ones recorded at training time. There is no fallback to an untrained or
randomly initialised model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from src import config
from src.scaling import FeaturePreprocessor

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class ArtifactError(RuntimeError):
    """Base class: the trained model cannot be used. `.hint` says how to fix it."""
    status = "error"
    hint = ""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint or self.hint

    def to_dict(self) -> dict:
        return {"state": self.status, "error_type": type(self).__name__,
                "message": str(self), "hint": self.hint}


class ModelNotTrainedError(ArtifactError):
    status = "not_trained"
    hint = ("Train the model once with:  python -m src.train   (after placing the "
            "CIC-IDS-2017 CSV files in datasets/CIC-IDS-2017/), or pull the trained "
            "files of models/ from your Git repository.")


class MissingArtifactsError(ArtifactError):
    status = "incomplete"
    hint = ("The models/ folder is incomplete. Restore all files listed in "
            "models/model_manifest.json (e.g. `git checkout -- models/` or `git lfs pull`), "
            "or retrain with:  python -m src.train")


class CorruptedArtifactError(ArtifactError):
    status = "corrupted"
    hint = ("A model file does not match the checksum recorded at training time. If you "
            "cloned with Git LFS, run `git lfs pull`; otherwise restore models/ from Git "
            "or retrain with:  python -m src.train")


class IncompatibleArtifactError(ArtifactError):
    status = "incompatible"
    hint = ("Install the versions in requirements.txt (Python 3.11/3.12, TensorFlow 2.16, "
            "Keras 3.15) or retrain with:  python -m src.train")


class InconsistentPredictionError(ArtifactError):
    status = "inconsistent"
    hint = ("The loaded model does not reproduce the predictions recorded when it was "
            "saved. The files may come from different training runs; restore the complete "
            "models/ folder from one run or retrain with:  python -m src.train")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def framework_versions() -> Dict[str, str]:
    import keras
    import tensorflow as tf

    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
    }


def _major_minor(version: str) -> tuple:
    parts = (version or "0.0").split(".")
    return tuple(int("".join(ch for ch in p if ch.isdigit()) or 0) for p in parts[:2])


def _is_lfs_pointer(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
        return head.startswith(b"version https://git-lfs.github.com/spec")
    except OSError:
        return False


def make_probe_inputs(preprocessor: FeaturePreprocessor, timesteps: int, n: int = 32,
                      seed: int = 12345) -> np.ndarray:
    """
    Deterministic probe windows in RAW feature space (values spread over
    each feature's training range). Not real traffic and not used for
    accuracy - only to check that the saved files reproduce the same
    probabilities on another machine.
    """
    rng = np.random.default_rng(seed)
    low = np.array([preprocessor.median[f] for f in preprocessor.input_features], dtype=np.float64)
    high = low.copy()
    for i, f in enumerate(preprocessor.features):
        j = preprocessor.input_features.index(f)
        low[j], high[j] = preprocessor.clip_low[i], preprocessor.clip_high[i]
    u = rng.random((n, timesteps, len(low)))
    return (low + u * (high - low)).astype(np.float32)


# --------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------
class ModelBundle:
    """A loaded, verified model + its preprocessing and metadata."""

    def __init__(self, model, preprocessor: FeaturePreprocessor, manifest: dict, load_info: dict):
        self.model = model
        self.preprocessor = preprocessor
        self.manifest = manifest
        self.load_info = load_info

    @property
    def classes(self) -> List[str]:
        return list(self.manifest["classes"])

    @property
    def feature_names(self) -> List[str]:
        return list(self.preprocessor.input_features)

    @property
    def timesteps(self) -> int:
        return int(self.manifest["architecture"]["timesteps"])

    @property
    def attack_threshold(self) -> float:
        return float(self.manifest["decision"]["attack_threshold"])

    @property
    def version(self) -> str:
        return self.manifest["model_version"]

    def predict_windows(self, raw_windows: np.ndarray, batch_size: int = None) -> np.ndarray:
        """raw_windows: (n, timesteps, len(feature_names)) in RAW feature units -> probabilities."""
        n, t, f = raw_windows.shape
        Z = self.preprocessor.transform(raw_windows.reshape(n * t, f)).reshape(n, t, -1)
        return self.model.predict(Z, batch_size=batch_size or config.INFERENCE_BATCH_SIZE, verbose=0)

    def predict_preprocessed(self, Z: np.ndarray, batch_size: int = None) -> np.ndarray:
        return self.model.predict(Z, batch_size=batch_size or config.INFERENCE_BATCH_SIZE, verbose=0)

    def decide(self, probs: np.ndarray):
        """
        Per-flow decision with the threshold calibrated on validation data:
        a flow is an attack when P(attack) = 1 - P(Normal) >= threshold; its
        class is then the most likely ATTACK class, otherwise "Normal".
        Returns (class_index array, p_attack array).
        """
        normal_idx = self.classes.index(config.NORMAL_CLASS)
        return decide(probs, normal_idx, self.attack_threshold)

    def status(self) -> dict:
        m = self.manifest
        return {
            "state": "ready",
            "model_version": m["model_version"],
            "created_at": m["created_at"],
            "classes": m["classes"],
            "num_features": len(self.preprocessor.features),
            "timesteps": self.timesteps,
            "attack_threshold": self.attack_threshold,
            "trained_with": m.get("framework", {}),
            "test_metrics": m.get("metrics", {}),
            "training_data": {k: m.get("training", {}).get("data", {}).get(k)
                              for k in ("files", "total_rows", "class_counts")},
            "load_info": self.load_info,
        }


def decide(probs: np.ndarray, normal_idx: int, threshold: float):
    p_attack = 1.0 - probs[:, normal_idx]
    attack_probs = probs.copy()
    attack_probs[:, normal_idx] = -1.0
    best_attack = np.argmax(attack_probs, axis=1)
    cls = np.where(p_attack >= threshold, best_attack, normal_idx)
    return cls, p_attack


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def save_bundle(model, preprocessor: FeaturePreprocessor, manifest: dict,
                models_dir: Optional[str] = None) -> Dict[str, str]:
    """
    Writes all artifacts to a staging folder, verifies they reload and
    reproduce the same probe predictions, then atomically replaces the
    files in models_dir. Returns {file name: final path}.
    """
    models_dir = models_dir or config.MODELS_DIR
    os.makedirs(models_dir, exist_ok=True)
    staging = os.path.join(models_dir, f".staging-{int(time.time())}")
    if os.path.exists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    try:
        model.save(os.path.join(staging, "model.keras"))
        model.save_weights(os.path.join(staging, "model.weights.h5"))
        preprocessor.save(os.path.join(staging, "preprocessing.json"))

        timesteps = int(manifest["architecture"]["timesteps"])
        probe_x = make_probe_inputs(preprocessor, timesteps)
        n, t, f = probe_x.shape
        z = preprocessor.transform(probe_x.reshape(n * t, f)).reshape(n, t, -1)
        probe_p = model.predict(z, verbose=0)
        np.savez_compressed(os.path.join(staging, "consistency_probe.npz"),
                            inputs=probe_x, probabilities=probe_p.astype(np.float32))

        manifest = dict(manifest)
        manifest["schema_version"] = config.MANIFEST_SCHEMA_VERSION
        manifest["files"] = {
            name: {"sha256": sha256_file(os.path.join(staging, name)),
                   "bytes": os.path.getsize(os.path.join(staging, name))}
            for name in config.ARTIFACT_FILES if name != "model_manifest.json"
        }
        with open(os.path.join(staging, "model_manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=False)

        # Verify the staged set exactly like the app will load it.
        load_bundle(staging)

        final = {}
        for name in config.ARTIFACT_FILES:
            dst = os.path.join(models_dir, name)
            os.replace(os.path.join(staging, name), dst)
            final[name] = dst
        return final
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_bundle(models_dir: Optional[str] = None, verify_probe: bool = True) -> ModelBundle:
    models_dir = models_dir or config.MODELS_DIR
    paths = {name: os.path.join(models_dir, name) for name in config.ARTIFACT_FILES}
    present = [n for n, p in paths.items() if os.path.exists(p)]
    if not present:
        raise ModelNotTrainedError(
            f"No trained model found in {models_dir}. DeepShield will not make predictions "
            f"until a model has been trained."
        )
    missing = [n for n in config.ARTIFACT_FILES if n not in present]
    if missing:
        raise MissingArtifactsError(f"Trained model is incomplete; missing file(s) in {models_dir}: {missing}")

    lfs = [n for n, p in paths.items() if _is_lfs_pointer(p)]
    if lfs:
        raise CorruptedArtifactError(
            f"These files are Git LFS pointers, not the real files: {lfs}",
            hint="Install Git LFS and run:  git lfs install  then  git lfs pull",
        )

    try:
        with open(paths["model_manifest.json"], "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (ValueError, OSError) as exc:
        raise CorruptedArtifactError(f"model_manifest.json cannot be read: {exc}")
    if manifest.get("schema_version") != config.MANIFEST_SCHEMA_VERSION:
        raise IncompatibleArtifactError(
            f"Manifest schema version {manifest.get('schema_version')} is not supported "
            f"(expected {config.MANIFEST_SCHEMA_VERSION}); the model was made by a different "
            f"DeepShield version."
        )

    for name, info in manifest.get("files", {}).items():
        actual = sha256_file(paths[name])
        if actual != info.get("sha256"):
            raise CorruptedArtifactError(
                f"{name} does not match the checksum recorded at training time "
                f"(expected {info.get('sha256', '?')[:12]}..., found {actual[:12]}...)."
            )
    unchecked = [n for n in config.ARTIFACT_FILES
                 if n != "model_manifest.json" and n not in manifest.get("files", {})]
    if unchecked:
        raise CorruptedArtifactError(f"Manifest has no checksum for: {unchecked}")

    try:
        preprocessor = FeaturePreprocessor.load(paths["preprocessing.json"])
    except (ValueError, KeyError, OSError) as exc:
        raise CorruptedArtifactError(f"preprocessing.json is invalid: {exc}")

    arch = manifest["architecture"]
    classes = manifest["classes"]
    if len(preprocessor.features) != arch["num_features"]:
        raise IncompatibleArtifactError(
            f"preprocessing.json has {len(preprocessor.features)} features but the model "
            f"expects {arch['num_features']}."
        )
    if config.NORMAL_CLASS not in classes:
        raise IncompatibleArtifactError(f"Class list {classes} has no '{config.NORMAL_CLASS}' class.")

    load_info = {"loaded_from": "model.keras", "warnings": []}
    saved = manifest.get("framework", {})
    current = framework_versions()
    for lib in ("tensorflow", "keras"):
        if _major_minor(saved.get(lib, "")) != _major_minor(current[lib]):
            load_info["warnings"].append(
                f"{lib} {current[lib]} installed, model saved with {saved.get(lib)}; "
                f"compatibility is verified with the consistency probe."
            )

    import keras

    model = None
    try:
        model = keras.models.load_model(paths["model.keras"], compile=False)
    except Exception as exc:  # version differences in serialisation
        load_info["warnings"].append(f"model.keras could not be deserialised ({type(exc).__name__}: {exc}); "
                                     f"rebuilt the architecture from the manifest and loaded model.weights.h5")
        try:
            from src.model import build_from_architecture
            import warnings

            model = build_from_architecture(arch)
            with warnings.catch_warnings():  # optimizer state is irrelevant for inference
                warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
                model.load_weights(paths["model.weights.h5"])
            load_info["loaded_from"] = "model.weights.h5 (rebuilt architecture)"
        except Exception as exc2:
            raise IncompatibleArtifactError(
                f"The model cannot be loaded with the installed TensorFlow/Keras "
                f"({current['tensorflow']}/{current['keras']}; saved with "
                f"{saved.get('tensorflow')}/{saved.get('keras')}): {type(exc2).__name__}: {exc2}"
            )

    in_shape = tuple(model.input_shape[1:])
    out_dim = model.output_shape[-1]
    if in_shape != (arch["timesteps"], arch["num_features"]) or out_dim != len(classes):
        raise IncompatibleArtifactError(
            f"Model shape {in_shape}->{out_dim} does not match the manifest "
            f"({arch['timesteps']}, {arch['num_features']})->{len(classes)}."
        )

    if verify_probe:
        with np.load(paths["consistency_probe.npz"]) as probe:
            x, expected = probe["inputs"], probe["probabilities"]
        n, t, f = x.shape
        if f != len(preprocessor.input_features):
            raise IncompatibleArtifactError("Consistency probe does not match the feature list.")
        z = preprocessor.transform(x.reshape(n * t, f)).reshape(n, t, -1)
        got = model.predict(z, verbose=0)
        diff = float(np.max(np.abs(got - expected)))
        load_info["probe_max_abs_diff"] = diff
        if not np.isfinite(diff) or diff > config.PROBE_TOLERANCE:
            raise InconsistentPredictionError(
                f"Reloaded model predictions differ from those recorded at training time "
                f"(max difference {diff:.2e} > tolerance {config.PROBE_TOLERANCE:.0e})."
            )

    logger.info(
        f"Loaded trained model {manifest['model_version']} ({len(preprocessor.features)} features, "
        f"{len(classes)} classes, attack threshold {manifest['decision']['attack_threshold']:.3f})"
    )
    for w in load_info["warnings"]:
        logger.warning(w)
    return ModelBundle(model, preprocessor, manifest, load_info)


def new_model_version() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def python_info() -> str:
    return sys.version.split()[0]
