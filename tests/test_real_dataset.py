"""
REAL-DATASET checks. Skipped unless the real CIC-IDS-2017 CSVs are in
datasets/CIC-IDS-2017 (or DATA_DIR) AND DEEPSHIELD_REAL_DATA=1 is set:

    $env:DEEPSHIELD_REAL_DATA = "1"; pytest -m real_dataset

They validate the schema of your downloaded files and, if a model has been
trained, that its stored evaluation came from that data. Real accuracy
itself is reported by `python -m src.train` / `python -m src.evaluate`.
"""

import json
import os

import pytest

from src import config, dataset, features

pytestmark = [pytest.mark.real_dataset, pytest.mark.slow]

REAL_DIR = os.path.join(config.BASE_DIR, "datasets", "CIC-IDS-2017")
if os.environ.get("DATA_DIR_REAL"):
    REAL_DIR = os.environ["DATA_DIR_REAL"]

requires_real = pytest.mark.skipif(
    os.environ.get("DEEPSHIELD_REAL_DATA") != "1" or not dataset.discover_csv_files(REAL_DIR),
    reason="real CIC-IDS-2017 CSVs not present / DEEPSHIELD_REAL_DATA != 1",
)


@requires_real
def test_all_official_files_present_and_valid():
    files = dataset.discover_csv_files(REAL_DIR)
    names = {os.path.basename(f) for f in files}
    assert set(config.OFFICIAL_DATASET_FILENAMES) <= names
    for f in files:
        assert dataset.validate_file(f) == [], f


@requires_real
def test_real_headers_contain_every_model_feature():
    files = dataset.discover_csv_files(REAL_DIR)
    header, _, _ = dataset._read_header(files[0])
    present = set(dataset._canonical_columns(header.columns).values())
    missing = [f for f in features.candidate_features(config.EXCLUDED_FEATURES) if f not in present]
    assert missing == []


@requires_real
def test_trained_model_was_trained_on_this_dataset():
    manifest_path = os.path.join(config.BASE_DIR, "models", "model_manifest.json")
    if not os.path.exists(manifest_path):
        pytest.skip("no trained model in models/")
    m = json.load(open(manifest_path, encoding="utf-8"))
    names = {os.path.basename(f) for f in m["training"]["data"]["files"]}
    assert set(config.OFFICIAL_DATASET_FILENAMES) <= names
    assert m["training"]["data"]["total_rows"] > 2_000_000
