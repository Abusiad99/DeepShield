"""
null_service.py
----------------
Null Object implementation of ICloudPredictionService.

Used automatically whenever Firestore is disabled (`FIRESTORE_ENABLED`
is not set), the `firebase-admin` package isn't installed, or the
Firestore client fails to initialize (missing/invalid credentials,
network unreachable, wrong project, ...). Every method is a safe no-op,
so the rest of the app -- and every route in src/cloud_api.py -- can
call the cloud service unconditionally without ever checking "is cloud
even configured?" first. This is the graceful-fallback mechanism: the
app, the local SQLite history, and the alert system keep working
exactly as before regardless of Firestore's state.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.cloud.interfaces import CloudPredictionRecord, ICloudPredictionService

logger = logging.getLogger(__name__)


class NullCloudPredictionService(ICloudPredictionService):
    """Inert stand-in used whenever the real Firestore backend isn't usable."""

    def __init__(
        self,
        reason: str = "Cloud (Firestore) integration is disabled.",
        status: str = "disabled",
    ):
        """
        Args:
            reason: human-readable explanation shown by health_check().
            status: "disabled" when FIRESTORE_ENABLED is false, or
                "unavailable" when Firestore was enabled but could not be
                initialised (missing package, bad credentials, ...), so
                /api/cloud/health doesn't report a failed setup as simply
                "disabled".
        """
        self._reason = reason
        self._status = status
        logger.info(f"Cloud service running in local-only mode ({status}): {reason}")

    def is_available(self) -> bool:
        return False

    def save_prediction(self, record: CloudPredictionRecord) -> bool:
        logger.debug(
            f"Skipped cloud upload for '{record.filename}' (cloud disabled: {self._reason})"
        )
        return False

    def get_history(
        self,
        limit: int = 50,
        predicted_class: Optional[str] = None,
        min_risk_score: Optional[float] = None,
        max_risk_score: Optional[float] = None,
    ) -> list[dict]:
        return []

    def get_statistics(self) -> dict:
        return {
            "total_predictions": 0,
            "total_attacks": 0,
            "total_alerts": 0,
            "by_class": {},
        }

    def get_analytics(self, days: int = 7) -> dict:
        return {"daily": [], "by_class": {}, "total_predictions": 0}

    def health_check(self) -> dict:
        return {"status": self._status, "backend": "none", "detail": self._reason}
