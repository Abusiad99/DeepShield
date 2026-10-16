"""Unit tests for src/db.py: prediction history and live detections (SQLite)."""

import pytest

pytestmark = pytest.mark.unit

from src import db


def test_init_db_creates_file(temp_db_path):
    db.init_db()
    import os
    assert os.path.exists(temp_db_path)


def test_save_and_fetch_prediction(temp_db_path):
    row_id = db.save_prediction(
        filename="test.csv",
        predicted_class="DDoS",
        confidence=0.95,
        risk_score=95.0,
        should_alert=True,
    )
    assert row_id == 1

    records = db.get_all_predictions()
    assert len(records) == 1
    assert records[0].filename == "test.csv"
    assert records[0].predicted_class == "DDoS"
    assert records[0].should_alert is True


def test_timestamp_defaults_to_iso_format(temp_db_path):
    db.save_prediction(
        filename="a.csv", predicted_class="Normal",
        confidence=0.5, risk_score=10.0, should_alert=False,
    )
    record = db.get_all_predictions()[0]
    # ISO 8601 timestamps contain a 'T' separator between date and time.
    assert "T" in record.timestamp


def test_search_predictions_by_class(temp_db_path):
    db.save_prediction("a.csv", "DDoS", 0.9, 90.0, True)
    db.save_prediction("b.csv", "Normal", 0.9, 5.0, False)

    results = db.search_predictions(predicted_class="DDoS")
    assert len(results) == 1
    assert results[0].filename == "a.csv"


def test_search_predictions_by_risk_range(temp_db_path):
    db.save_prediction("low.csv", "Normal", 0.9, 5.0, False)
    db.save_prediction("high.csv", "DDoS", 0.95, 95.0, True)

    results = db.search_predictions(min_risk_score=50)
    assert len(results) == 1
    assert results[0].filename == "high.csv"


def test_get_stats_counts_attacks_correctly(temp_db_path):
    db.save_prediction("a.csv", "Normal", 0.9, 5.0, False)
    db.save_prediction("b.csv", "DDoS", 0.9, 90.0, True)
    db.save_prediction("c.csv", "PortScan", 0.9, 92.0, True)

    stats = db.get_stats()
    assert stats["total_predictions"] == 3
    assert stats["total_attacks"] == 2
    assert stats["total_alerts"] == 2
    assert stats["by_class"]["DDoS"] == 1


def test_clear_history_deletes_all_rows(temp_db_path):
    db.save_prediction("a.csv", "Normal", 0.9, 5.0, False)
    deleted = db.clear_history()
    assert deleted == 1
    assert db.get_all_predictions() == []


def test_get_daily_counts_groups_by_date(temp_db_path):
    today = "2026-01-15T10:00:00+00:00"
    db.save_prediction("a.csv", "Normal", 0.9, 5.0, False, timestamp=today)
    db.save_prediction("b.csv", "DDoS", 0.9, 90.0, True, timestamp=today)

    daily = db.get_daily_counts(days=7)
    assert len(daily) == 1
    assert daily[0]["date"] == "2026-01-15"
    assert daily[0]["total"] == 2
    assert daily[0]["attacks"] == 1


def test_old_database_is_migrated_in_place(temp_db_path):
    """A history file created by the previous release (6 data columns) keeps working."""
    import sqlite3

    conn = sqlite3.connect(temp_db_path)
    conn.execute("""CREATE TABLE prediction_history (id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL, filename TEXT NOT NULL, predicted_class TEXT NOT NULL,
        confidence REAL NOT NULL, risk_score REAL NOT NULL, should_alert INTEGER NOT NULL)""")
    conn.execute("INSERT INTO prediction_history (timestamp, filename, predicted_class, confidence, "
                 "risk_score, should_alert) VALUES ('2026-01-01T00:00:00', 'old.csv', 'Normal', 0.9, 10, 0)")
    conn.commit()
    conn.close()

    db.save_prediction("new.csv", "DoS", 0.9, 95.0, True, source="upload", model_version="v1",
                       flows=100, attack_flows=40)
    records = db.get_all_predictions()
    assert {r.filename for r in records} == {"old.csv", "new.csv"}
    new = [r for r in records if r.filename == "new.csv"][0]
    assert (new.model_version, new.flows, new.attack_flows, new.source) == ("v1", 100, 40, "upload")


def test_live_detections_round_trip(temp_db_path):
    row = {"timestamp": "2026-10-16T10:00:00+00:00", "src_ip": "10.0.0.66", "dst_ip": "10.0.0.9",
           "src_port": 55555, "dst_port": 22, "protocol": "6", "predicted_class": "PortScan",
           "attack_probability": 0.97, "model_version": "v1", "drift": 0.05, "source": "pcap"}
    assert db.save_live_detections([row, {**row, "dst_port": 23}]) == 2
    assert db.get_live_stats() == {"total_detections": 2, "by_class": {"PortScan": 2}}
    assert db.get_live_detections(1)[0]["dst_port"] == 23
