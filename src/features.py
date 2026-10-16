"""
features.py
-----------
The CIC-IDS-2017 flow-feature schema, and the name aliases used by the
tools that produce the same features from network traffic.

CIC-IDS-2017 was generated with CICFlowMeter. The same flow statistics
(durations and inter-arrival times in MICROSECONDS, lengths in bytes,
rates per second) are produced by:

* the Java CICFlowMeter (V3/V4) -- abbreviated headers such as
  "Tot Fwd Pkts", "Flow Byts/s", "Dst Port";
* the Python `cicflowmeter` package used by `python -m src.live` --
  snake_case keys such as "tot_fwd_pkts", "flow_byts_s", "dst_port".

All three naming styles are mapped to the canonical CIC-IDS-2017 names
below, so uploads, live flows and training data share one feature order.
"""

import re

# The 78 flow features of the official MachineLearningCSV files, in file
# order (leading spaces of the original headers removed). "Fwd Header
# Length.1" is the pandas name of the duplicated "Fwd Header Length" column.
CICIDS2017_FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# Columns that identify a flow rather than describe it. They exist in the
# "TrafficLabelling" (GeneratedLabelledFlows) variant of the dataset and
# in CICFlowMeter output; they are never used as model inputs (they would
# let the model memorise the lab's IP addresses).
IDENTIFIER_COLUMNS = [
    "Flow ID", "Source IP", "Source Port", "Destination IP", "Protocol", "Timestamp",
    "Src IP", "Src Port", "Dst IP",
]

# Minimum columns a CSV must contain to be accepted as CIC-IDS-2017 data.
CORE_FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Fwd Packet Length Mean", "Bwd Packet Length Mean",
]

# CICFlowMeter V4 (Java) and Python `cicflowmeter` names -> canonical name.
# Keys are written in CICFlowMeter V4 style; both styles normalise to the
# same key (see normalize_column_name), e.g. "Flow Byts/s" and
# "flow_byts_s" -> "flow byts s".
_CICFLOWMETER_NAMES = {
    "Dst Port": "Destination Port",
    "Flow Duration": "Flow Duration",
    "Tot Fwd Pkts": "Total Fwd Packets",
    "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets",
    "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Flow IAT Mean": "Flow IAT Mean",
    "Flow IAT Std": "Flow IAT Std",
    "Flow IAT Max": "Flow IAT Max",
    "Flow IAT Min": "Flow IAT Min",
    "Fwd IAT Tot": "Fwd IAT Total",
    "Fwd IAT Mean": "Fwd IAT Mean",
    "Fwd IAT Std": "Fwd IAT Std",
    "Fwd IAT Max": "Fwd IAT Max",
    "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Bwd IAT Mean": "Bwd IAT Mean",
    "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max",
    "Bwd IAT Min": "Bwd IAT Min",
    "Fwd PSH Flags": "Fwd PSH Flags",
    "Bwd PSH Flags": "Bwd PSH Flags",
    "Fwd URG Flags": "Fwd URG Flags",
    "Bwd URG Flags": "Bwd URG Flags",
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "CWE Flag Count": "CWE Flag Count",
    "CWR Flag Count": "CWE Flag Count",   # python cicflowmeter spells it "cwr_flag_count"
    "ECE Flag Cnt": "ECE Flag Count",
    "Down/Up Ratio": "Down/Up Ratio",
    "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Fwd Byts/b Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Pkts/b Avg": "Fwd Avg Packets/Bulk",
    "Fwd Blk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Byts/b Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Pkts/b Avg": "Bwd Avg Packets/Bulk",
    "Bwd Blk Rate Avg": "Bwd Avg Bulk Rate",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
    "Active Mean": "Active Mean",
    "Active Std": "Active Std",
    "Active Max": "Active Max",
    "Active Min": "Active Min",
    "Idle Mean": "Idle Mean",
    "Idle Std": "Idle Std",
    "Idle Max": "Idle Max",
    "Idle Min": "Idle Min",
}

# Word-level aliases applied during normalisation ("Dest_Port", "dst-port").
_WORD_ALIASES = {
    "dest": "destination", "dst": "destination", "src": "source",
    "pkts": "packets", "pkt": "packet", "len": "length", "lens": "length",
    "avg": "mean", "average": "mean", "cnt": "count", "cnts": "count",
    "flg": "flag", "flgs": "flag", "flags": "flag", "num": "number",
    "byte": "bytes", "byts": "bytes", "sec": "s", "second": "s", "seconds": "s",
    "tot": "total",
}


def normalize_column_name(name) -> str:
    """
    Normalises a column name for MATCHING only: lower-case, treats
    _ - / . as spaces, collapses whitespace, expands common abbreviations.
    The canonical name is what ends up in the data; normalisation never
    leaks into the data itself.
    """
    s = re.sub(r"[_\-/.]+", " ", str(name).strip().lower())
    s = re.sub(r"\s+", " ", s).strip()
    words = [_WORD_ALIASES.get(w, w) for w in s.split(" ") if w]
    return " ".join(words)


def _build_alias_index():
    index = {}
    for canonical in CICIDS2017_FEATURES + IDENTIFIER_COLUMNS + ["Label"]:
        index.setdefault(normalize_column_name(canonical), canonical)
    for alias, canonical in _CICFLOWMETER_NAMES.items():
        index.setdefault(normalize_column_name(alias), canonical)
    return index


# normalised name -> canonical CIC-IDS-2017 name
ALIAS_INDEX = _build_alias_index()


def canonical_name(name):
    """Canonical CIC-IDS-2017 name for any known spelling, else None."""
    return ALIAS_INDEX.get(normalize_column_name(name))


def candidate_features(excluded=None):
    """Feature columns the trainer may use (all flow features minus exclusions)."""
    excluded = set(excluded or [])
    return [f for f in CICIDS2017_FEATURES if f not in excluded]
