"""Unit tests for src/features.py: CIC-IDS-2017 schema and CICFlowMeter name aliases."""

import pytest

from src import features

pytestmark = pytest.mark.unit


def test_schema_has_78_unique_features():
    assert len(features.CICIDS2017_FEATURES) == 78
    assert len(set(features.CICIDS2017_FEATURES)) == 78


def test_canonical_names_normalise_uniquely():
    normalised = [features.normalize_column_name(f) for f in features.CICIDS2017_FEATURES]
    assert len(set(normalised)) == len(normalised)


@pytest.mark.parametrize("alias,canonical", [
    # Java CICFlowMeter V4 headers
    ("Dst Port", "Destination Port"),
    ("Tot Fwd Pkts", "Total Fwd Packets"),
    ("TotLen Bwd Pkts", "Total Length of Bwd Packets"),
    ("Flow Byts/s", "Flow Bytes/s"),
    ("Fwd IAT Tot", "Fwd IAT Total"),
    ("Init Fwd Win Byts", "Init_Win_bytes_forward"),
    ("Pkt Size Avg", "Average Packet Size"),
    # Python cicflowmeter keys
    ("dst_port", "Destination Port"),
    ("flow_byts_s", "Flow Bytes/s"),
    ("bwd_pkts_s", "Bwd Packets/s"),
    ("fwd_seg_size_min", "min_seg_size_forward"),
    ("cwr_flag_count", "CWE Flag Count"),
    ("pkt_len_var", "Packet Length Variance"),
    # CIC-IDS-2017 headers with leading spaces / different case
    (" Flow IAT Mean", "Flow IAT Mean"),
    ("FLOW DURATION", "Flow Duration"),
    ("src_ip", "Source IP"),
])
def test_aliases_map_to_canonical(alias, canonical):
    assert features.canonical_name(alias) == canonical


def test_candidate_features_respect_exclusions():
    cand = features.candidate_features(["Fwd Header Length.1"])
    assert "Fwd Header Length.1" not in cand and len(cand) == 77
    assert not set(features.IDENTIFIER_COLUMNS) & set(cand)
