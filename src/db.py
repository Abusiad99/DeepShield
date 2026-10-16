"""
db.py
-----
Lightweight SQLite helper module for the prediction history feature.

Encapsulates every piece of raw SQL in one place so the rest of the
project (app.py, dashboard.py, tests) only ever calls small, typed
helper functions instead of writing SQL directly. The database file and
table are created automatically the first time this module is used, so
no manual migration step is required.

This module is purely additive: it does not touch the existing
preprocessing / training / prediction pipeline in any way.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator, Optional

from src import config

logger = logging.getLogger(__name__)

_TABLE_NAME = "prediction_history"

_CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {_TABLE_NAME} (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    filename        TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence      REAL NOT NULL,
    risk_score      REAL NOT NULL,
    should_alert    INTEGER NOT NULL
);
"""

_CREATE_INDEX_SQL = f"""
CREATE INDEX IF NOT EXISTS idx_{_TABLE_NAME}_timestamp
    ON {_TABLE_NAME} (timestamp);
"""

# Columns added after the first release; added automatically to existing
# databases (ALTER TABLE ... ADD COLUMN), so old history files keep working.
_EXTRA_COLUMNS = {
    "source": "TEXT",          # upload / api / live
    "model_version": "TEXT",   # version of the trained model that produced it
    "flows": "INTEGER",        # flows (rows) analysed
    "attack_flows": "INTEGER", # flows classified as attacks
}

_LIVE_TABLE = "live_detections"
_CREATE_LIVE_SQL = f"""
CREATE TABLE IF NOT EXISTS {_LIVE_TABLE} (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp        TEXT NOT NULL,
    src_ip           TEXT,
    dst_ip           TEXT,
    src_port         INTEGER,
    dst_port         INTEGER,
    protocol         TEXT,
    predicted_class  TEXT NOT NULL,
    attack_probability REAL NOT NULL,
    model_version    TEXT,
    drift            REAL,
    source           TEXT
);
"""


@dataclass
class PredictionRecord:
    """Typed representation of one row in prediction_history."""

    id: int
    timestamp: str
    filename: str
    predicted_class: str
    confidence: float
    risk_score: float
    should_alert: bool
    source: Optional[str] = None
    model_version: Optional[str] = None
    flows: Optional[int] = None
    attack_flows: Optional[int] = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "PredictionRecord":
        return cls(
            id=row["id"],
            timestamp=row["timestamp"],
            filename=row["filename"],
            predicted_class=row["predicted_class"],
            confidence=row["confidence"],
            risk_score=row["risk_score"],
            should_alert=bool(row["should_alert"]),
            source=row["source"] if "source" in row.keys() else None,
            model_version=row["model_version"] if "model_version" in row.keys() else None,
            flows=row["flows"] if "flows" in row.keys() else None,
            attack_flows=row["attack_flows"] if "attack_flows" in row.keys() else None,
        )


def get_db_path() -> str:
    """Returns the configured SQLite database file path."""
    return config.DATABASE_PATH


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """
    Yields a SQLite connection with row access by column name.

    Ensures the parent directory and the table exist before handing back
    the connection, so every caller automatically gets a ready-to-use
    database without needing a separate "init" step.
    """
    import os

    os.makedirs(os.path.dirname(get_db_path()) or ".", exist_ok=True)
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(_CREATE_TABLE_SQL)
        conn.execute(_CREATE_INDEX_SQL)
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({_TABLE_NAME})")}
        for col, ctype in _EXTRA_COLUMNS.items():
            if col not in existing:
                conn.execute(f"ALTER TABLE {_TABLE_NAME} ADD COLUMN {col} {ctype}")
        conn.execute(_CREATE_LIVE_SQL)
        conn.commit()
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Explicitly creates the database file and table if missing."""
    with get_connection():
        pass
    logger.info(f"Prediction history database ready at {get_db_path()}")


def save_prediction(
    filename: str,
    predicted_class: str,
    confidence: float,
    risk_score: float,
    should_alert: bool,
    timestamp: Optional[str] = None,
    source: Optional[str] = None,
    model_version: Optional[str] = None,
    flows: Optional[int] = None,
    attack_flows: Optional[int] = None,
) -> int:
    """
    Persists one successful prediction to prediction_history.

    Args:
        filename: name of the uploaded CSV file.
        predicted_class: predicted attack class label.
        confidence: model softmax confidence for the predicted class.
        risk_score: computed 0-100 risk score.
        should_alert: whether risk_score crossed the alert threshold.
        timestamp: ISO-8601 timestamp string; current UTC time if omitted.

    Returns:
        The autoincremented id of the inserted row.
    """
    ts = timestamp or datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        cursor = conn.execute(
            f"""
            INSERT INTO {_TABLE_NAME}
                (timestamp, filename, predicted_class, confidence, risk_score, should_alert,
                 source, model_version, flows, attack_flows)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, filename, predicted_class, float(confidence), float(risk_score), int(bool(should_alert)),
             source, model_version, None if flows is None else int(flows),
             None if attack_flows is None else int(attack_flows)),
        )
        conn.commit()
        row_id = cursor.lastrowid

    logger.info(
        f"Saved prediction history #{row_id}: {filename} -> {predicted_class} "
        f"(risk_score={risk_score})"
    )
    return row_id


def get_all_predictions(limit: Optional[int] = None) -> list[PredictionRecord]:
    """Returns predictions ordered newest-first, optionally limited."""
    query = f"SELECT * FROM {_TABLE_NAME} ORDER BY timestamp DESC"
    params: tuple = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [PredictionRecord.from_row(r) for r in rows]


def search_predictions(
    filename: Optional[str] = None,
    predicted_class: Optional[str] = None,
    min_risk_score: Optional[float] = None,
    max_risk_score: Optional[float] = None,
    should_alert: Optional[bool] = None,
    limit: Optional[int] = None,
) -> list[PredictionRecord]:
    """Filters prediction history by any combination of the given fields."""
    clauses = []
    params: list = []

    if filename:
        clauses.append("filename LIKE ?")
        params.append(f"%{filename}%")
    if predicted_class:
        clauses.append("predicted_class = ?")
        params.append(predicted_class)
    if min_risk_score is not None:
        clauses.append("risk_score >= ?")
        params.append(min_risk_score)
    if max_risk_score is not None:
        clauses.append("risk_score <= ?")
        params.append(max_risk_score)
    if should_alert is not None:
        clauses.append("should_alert = ?")
        params.append(int(should_alert))

    query = f"SELECT * FROM {_TABLE_NAME}"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY timestamp DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(query, tuple(params)).fetchall()
    return [PredictionRecord.from_row(r) for r in rows]


def get_stats() -> dict:
    """
    Returns aggregate stats used by the dashboard:
    total predictions, total attacks (non-Normal), and per-class counts.
    """
    with get_connection() as conn:
        total = conn.execute(f"SELECT COUNT(*) AS c FROM {_TABLE_NAME}").fetchone()["c"]
        attacks = conn.execute(
            f"SELECT COUNT(*) AS c FROM {_TABLE_NAME} WHERE predicted_class != 'Normal'"
        ).fetchone()["c"]
        by_class_rows = conn.execute(
            f"SELECT predicted_class, COUNT(*) AS c FROM {_TABLE_NAME} "
            f"GROUP BY predicted_class ORDER BY c DESC"
        ).fetchall()
        alerts = conn.execute(
            f"SELECT COUNT(*) AS c FROM {_TABLE_NAME} WHERE should_alert = 1"
        ).fetchone()["c"]

    return {
        "total_predictions": total,
        "total_attacks": attacks,
        "total_alerts": alerts,
        "by_class": {row["predicted_class"]: row["c"] for row in by_class_rows},
    }


def clear_history() -> int:
    """Deletes all rows from prediction_history. Returns number of rows deleted."""
    with get_connection() as conn:
        cursor = conn.execute(f"DELETE FROM {_TABLE_NAME}")
        conn.commit()
        return cursor.rowcount


def get_daily_counts(days: int = 7) -> list[dict]:
    """
    Returns per-day prediction counts (total + attacks) for the most
    recent `days` days, grouped by the date portion of the stored
    ISO-8601 timestamp.

    This is purely additive to the existing history feature and is used
    as the local-fallback analytics source (src/cloud_api.py) whenever
    the Firestore cloud backend is disabled or unreachable, so
    /api/cloud/analytics always returns something useful.
    """
    query = f"""
        SELECT substr(timestamp, 1, 10) AS date,
               COUNT(*) AS total,
               SUM(CASE WHEN predicted_class != 'Normal' THEN 1 ELSE 0 END) AS attacks
        FROM {_TABLE_NAME}
        GROUP BY date
        ORDER BY date DESC
        LIMIT ?
    """
    with get_connection() as conn:
        rows = conn.execute(query, (days,)).fetchall()

    daily = [
        {"date": row["date"], "total": row["total"], "attacks": row["attacks"] or 0}
        for row in rows
    ]
    daily.sort(key=lambda d: d["date"])
    return daily


# --------------------------------------------------------------------------
# Live monitor detections (python -m src.live)
# --------------------------------------------------------------------------
def save_live_detections(rows: list) -> int:
    """Stores flows the live monitor classified as attacks. rows: list of dicts."""
    if not rows:
        return 0
    with get_connection() as conn:
        conn.executemany(
            f"""INSERT INTO {_LIVE_TABLE} (timestamp, src_ip, dst_ip, src_port, dst_port, protocol,
                predicted_class, attack_probability, model_version, drift, source)
                VALUES (:timestamp, :src_ip, :dst_ip, :src_port, :dst_port, :protocol,
                :predicted_class, :attack_probability, :model_version, :drift, :source)""",
            rows,
        )
        conn.commit()
    return len(rows)


def get_live_detections(limit: int = 200) -> list:
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM {_LIVE_TABLE} ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(r) for r in rows]


def get_live_stats() -> dict:
    with get_connection() as conn:
        total = conn.execute(f"SELECT COUNT(*) AS c FROM {_LIVE_TABLE}").fetchone()["c"]
        by_class = conn.execute(
            f"SELECT predicted_class, COUNT(*) AS c FROM {_LIVE_TABLE} GROUP BY predicted_class ORDER BY c DESC"
        ).fetchall()
    return {"total_detections": total, "by_class": {r["predicted_class"]: r["c"] for r in by_class}}
