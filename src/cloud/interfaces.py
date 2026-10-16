"""
interfaces.py
-------------
Abstract contract for cloud-backed prediction storage and analytics.

Every concrete backend (Firestore, a future BigQuery/Mongo backend, a
test double, ...) implements `ICloudPredictionService`. Callers
(app.py, src/cloud_api.py) depend only on this interface -- never on a
concrete class -- which is what lets the app run happily with cloud
storage enabled, disabled, unconfigured, or temporarily unreachable
without a single `if firestore_is_on:` branch anywhere else in the
codebase (Dependency Inversion Principle).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CloudPredictionRecord:
    """
    Transport object for one prediction, independent of both the local
    SQLite schema (src/db.py:PredictionRecord) and Firestore's document
    format. Keeps the cloud layer decoupled from either concrete store.
    """

    filename: str
    predicted_class: str
    confidence: float
    risk_score: float
    should_alert: bool
    timestamp: str
    probabilities: Optional[dict] = field(default=None)


class ICloudPredictionService(ABC):
    """
    Contract for a cloud-backed prediction store + analytics provider.

    Implementations must never let an internal failure propagate out of
    `save_prediction()` in a way that could break the caller's HTTP
    response -- return False and log instead of raising, so a prediction
    request always succeeds locally even if the cloud write failed.
    """

    @abstractmethod
    def is_available(self) -> bool:
        """True if this service is actually usable right now."""
        raise NotImplementedError

    @abstractmethod
    def save_prediction(self, record: CloudPredictionRecord) -> bool:
        """Persists one prediction to the cloud. Returns success/failure."""
        raise NotImplementedError

    @abstractmethod
    def get_history(
        self,
        limit: int = 50,
        predicted_class: Optional[str] = None,
        min_risk_score: Optional[float] = None,
        max_risk_score: Optional[float] = None,
    ) -> list[dict]:
        """Returns prediction records, newest first, optionally filtered."""
        raise NotImplementedError

    @abstractmethod
    def get_statistics(self) -> dict:
        """Returns aggregate counters: totals, attacks, alerts, by_class."""
        raise NotImplementedError

    @abstractmethod
    def get_analytics(self, days: int = 7) -> dict:
        """Returns a daily time series plus the same aggregate counters."""
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> dict:
        """Returns {'status': ..., 'backend': ..., 'detail': ...}."""
        raise NotImplementedError
