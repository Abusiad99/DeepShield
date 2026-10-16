"""
cloud_api.py
------------
Flask Blueprint exposing DeepShield's cloud computing APIs:

    GET /api/cloud/health       -> Firestore connectivity status
    GET /api/cloud/history      -> prediction history (Firestore, or a
                                    local SQLite fallback)
    GET /api/cloud/statistics   -> aggregate counters (Firestore, or a
                                    local SQLite fallback)
    GET /api/cloud/analytics    -> daily time series + per-class counts
                                    (Firestore, or a local SQLite fallback)

Kept in its own module (rather than added directly to app.py) so the
cloud-specific routing logic is isolated from the core
upload/predict/history routes -- a Single Responsibility split that also
makes this blueprint trivially unit-testable on its own.

Graceful fallback: every read endpoint first tries the configured cloud
service (src/cloud/factory.py). If the cloud service reports itself
unavailable, or a call to it raises after its own internal retries are
exhausted, the endpoint transparently falls back to the equivalent
local SQLite query (src/db.py) instead of returning an error -- the
response is always still useful, just marked with
`"source": "local_fallback"` so callers can tell the difference.
"""

from __future__ import annotations

import logging

from flask import Blueprint, jsonify, request

from src import db
from src.cloud.factory import get_cloud_service

logger = logging.getLogger(__name__)

cloud_bp = Blueprint("cloud_api", __name__, url_prefix="/api/cloud")

MAX_HISTORY_LIMIT = 500


@cloud_bp.route("/health", methods=["GET"])
def cloud_health():
    """Reports whether the Firestore cloud backend is connected, disabled, or erroring."""
    service = get_cloud_service()
    return jsonify(service.health_check()), 200


@cloud_bp.route("/history", methods=["GET"])
def cloud_history():
    """
    Returns prediction history, optionally filtered by query params:
    limit, predicted_class, min_risk_score, max_risk_score.
    """
    limit = request.args.get("limit", default=50, type=int)
    # Bound the page size: a negative value meant "no limit" in SQLite (the
    # whole table) and very large values are rejected by Firestore.
    limit = max(1, min(limit if limit is not None else 50, MAX_HISTORY_LIMIT))
    predicted_class = request.args.get("predicted_class", default=None, type=str)
    min_risk_score = request.args.get("min_risk_score", default=None, type=float)
    max_risk_score = request.args.get("max_risk_score", default=None, type=float)

    service = get_cloud_service()
    if service.is_available():
        try:
            records = service.get_history(
                limit=limit,
                predicted_class=predicted_class,
                min_risk_score=min_risk_score,
                max_risk_score=max_risk_score,
            )
            return jsonify(
                {"source": "firestore", "count": len(records), "records": records}
            ), 200
        except Exception as exc:
            logger.error(
                f"Firestore history query failed; falling back to local SQLite: {exc}"
            )

    local_records = db.search_predictions(
        predicted_class=predicted_class,
        min_risk_score=min_risk_score,
        max_risk_score=max_risk_score,
        limit=limit,
    )
    payload = [record.__dict__ for record in local_records]
    return jsonify(
        {"source": "local_fallback", "count": len(payload), "records": payload}
    ), 200


@cloud_bp.route("/statistics", methods=["GET"])
def cloud_statistics():
    """Returns aggregate counters: total predictions, attacks, alerts, by_class."""
    service = get_cloud_service()
    if service.is_available():
        try:
            stats = service.get_statistics()
            return jsonify({"source": "firestore", **stats}), 200
        except Exception as exc:
            logger.error(
                f"Firestore statistics query failed; falling back to local SQLite: {exc}"
            )

    stats = db.get_stats()
    return jsonify({"source": "local_fallback", **stats}), 200


@cloud_bp.route("/analytics", methods=["GET"])
def cloud_analytics():
    """Returns a per-day prediction time series plus per-class counts."""
    days = request.args.get("days", default=7, type=int)
    days = max(1, min(days if days is not None else 7, 90))  # sane bounds regardless of caller input

    service = get_cloud_service()
    if service.is_available():
        try:
            analytics = service.get_analytics(days=days)
            return jsonify({"source": "firestore", **analytics}), 200
        except Exception as exc:
            logger.error(
                f"Firestore analytics query failed; falling back to local SQLite: {exc}"
            )

    stats = db.get_stats()
    daily = db.get_daily_counts(days=days)
    return jsonify(
        {
            "source": "local_fallback",
            "daily": daily,
            "by_class": stats.get("by_class", {}),
            "total_predictions": stats.get("total_predictions", 0),
        }
    ), 200
