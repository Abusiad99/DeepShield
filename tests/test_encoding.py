"""Unit tests for src/encoding.py: label mapping and inference feature preparation."""

import numpy as np
import pandas as pd
import pytest

from src import config, encoding
from src.cleaning import InsufficientDataError

pytestmark = pytest.mark.unit

FEATS = ["Flow Duration", "Total Fwd Packets", "Flow Bytes/s", "Destination Port", "SYN Flag Count"]
MED = {f: float(i + 100) for i, f in enumerate(FEATS)}


@pytest.mark.parametrize("raw,expected", [
    ("BENIGN", "Normal"), ("DDoS", "DDoS"), ("DoS Hulk", "DoS"), ("DoS slowloris", "DoS"),
    ("PortScan", "PortScan"), ("SSH-Patator", "Brute Force"), ("Bot", "Bot"),
    ("Web Attack � XSS", "Web Attack"), ("Web Attack – Sql Injection", "Web Attack"),
    ("Heartbleed", "Other"), ("Infiltration", "Other"), ("Never Seen", "Other"), (" BENIGN ", "Normal"),
])
def test_label_mapping(raw, expected):
    assert encoding.map_single_label(raw) == expected


def test_every_mapped_class_is_a_target_class():
    assert set(config.LABEL_MAP.values()) | {config.DEFAULT_LABEL} <= set(config.TARGET_CLASSES)


def test_cicflowmeter_style_columns_are_resolved_in_training_order():
    df = pd.DataFrame({"syn_flag_cnt": [1], "dst_port": [80], "flow_byts_s": ["1,000"],
                       "tot_fwd_pkts": [3], "flow_duration": [10], "src_ip": ["1.2.3.4"]})
    X, d = encoding.prepare_inference_features(df, FEATS, MED)
    assert X.tolist() == [[10, 3, 1000, 80, 1]]
    assert d["reliability"] == "full" and d["matched_columns"] == 5


def test_low_feature_coverage_is_rejected_not_invented():
    df = pd.DataFrame({"Flow Duration": [1], "Destination Port": [80]})
    with pytest.raises(InsufficientDataError) as exc:
        encoding.prepare_inference_features(df, FEATS, MED, min_coverage=0.9)
    assert "2 of the model's 5" in str(exc.value)


def test_missing_and_bad_cells_are_imputed_and_flagged():
    df = pd.DataFrame({"Flow Duration": [1, "N/A"], "Total Fwd Packets": [2, 3],
                       "Flow Bytes/s": [np.inf, 5], "Destination Port": [80, 443]})
    X, d = encoding.prepare_inference_features(df, FEATS, MED, min_coverage=0.5)
    assert d["reliability"] == "degraded"
    assert d["missing_columns"] == ["SYN Flag Count"]
    assert d["imputed_cells"] == 2
    assert X[1, 0] == MED["Flow Duration"] and X[0, 2] == MED["Flow Bytes/s"]
    assert (X[:, 4] == MED["SYN Flag Count"]).all()


def test_fuzzy_match_is_reported():
    df = pd.DataFrame({"Flow Duratoin": [1], "Total Fwd Packets": [2], "Flow Bytes/s": [3],
                       "Destination Port": [4], "SYN Flag Count": [0]})
    _, d = encoding.prepare_inference_features(df, FEATS, MED)
    assert d["fuzzy_matched_columns"] == {"Flow Duration": "Flow Duratoin"}
