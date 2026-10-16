"""
TEST-ONLY generator of CIC-IDS-2017-SHAPED CSV files.

The files have the exact header layout of the official MachineLearningCSV
files (leading spaces, the duplicated "Fwd Header Length" column, real
label strings incl. the mangled "Web Attack � ..." separator) but the
VALUES ARE RANDOM. They exist only to exercise the training / saving /
loading code paths in automated tests. Nothing measured on them says
anything about real detection accuracy, and they are never written into
datasets/ or shipped with the project.
"""

import numpy as np
import pandas as pd

from src.features import CICIDS2017_FEATURES

LABELS = ["BENIGN", "DoS Hulk", "DDoS", "PortScan", "FTP-Patator",
          "Web Attack � Brute Force", "Bot", "Infiltration"]


def make_frame(n_rows: int, seed: int, attack_share: float = 0.4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = []
    while len(labels) < n_rows:  # bursts of consecutive flows, like real captures
        if rng.random() < attack_share:
            lab = LABELS[1 + rng.integers(len(LABELS) - 1)]
        else:
            lab = LABELS[0]
        labels.extend([lab] * int(rng.integers(20, 120)))
    labels = labels[:n_rows]
    idx = np.array([LABELS.index(l) for l in labels], dtype=float)
    cols = {}
    for j, name in enumerate(CICIDS2017_FEATURES):
        if name == "Fwd Header Length.1":
            continue
        if name in ("Bwd PSH Flags", "Bwd URG Flags", "Fwd Avg Bytes/Bulk"):
            cols[name] = np.zeros(n_rows)            # constant columns, like the real data
            continue
        base = rng.lognormal(mean=2 + (j % 7), sigma=1.0, size=n_rows)
        cols[name] = np.round(base * (1 + idx * ((j % 5) + 1) / 3), 3)
    df = pd.DataFrame(cols)
    df.insert(df.columns.get_loc("Fwd Header Length") + 1, "Fwd Header Length.1", df["Fwd Header Length"])
    bad = rng.choice(n_rows, 10, replace=False)
    df.loc[bad[:5], "Flow Bytes/s"] = np.inf     # like the real files ("Infinity")
    df.loc[bad[5:], "Flow Bytes/s"] = np.nan
    df["Label"] = labels
    return df


def write_csv(path, n_rows: int, seed: int, attack_share: float = 0.4, encoding: str = "utf-8"):
    df = make_frame(n_rows, seed, attack_share)
    if encoding.lower() in ("cp1252", "windows-1252"):
        # The TrafficLabelling variant stores the separator as byte 0x96 ("–" in cp1252).
        df["Label"] = df["Label"].str.replace("\ufffd", "\u2013", regex=False)
    header = [" " + c if c not in ("Destination Port",) else c for c in df.columns]
    header = [h.replace("Fwd Header Length.1", "Fwd Header Length") for h in header]  # real duplicate header
    with open(path, "w", encoding=encoding, newline="") as fh:
        fh.write(",".join(header) + "\n")
        df.to_csv(fh, header=False, index=False)
    return df
