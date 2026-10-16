"""
factory.py
----------
Single entry point for obtaining the process-wide cloud service
instance. Everything else in the project (app.py, src/cloud_api.py,
tests) should call `get_cloud_service()` instead of importing a
concrete backend directly -- this is what lets the concrete backend be
swapped or mocked without touching any calling code.

Selection logic:
    1. If `config.FIRESTORE_ENABLED` is falsy -> NullCloudPredictionService.
    2. Otherwise, try to construct FirestoreCloudPredictionService. If
       its own initialization fails for any reason (package not
       installed, bad/missing credentials, network unreachable) ->
       fall back to NullCloudPredictionService and log a clear warning.

The result is cached as a module-level singleton so the Firestore
client (and its underlying HTTP/gRPC connection pool) is created at
most once per process, not once per request.
"""

from __future__ import annotations

import logging
import threading

from src import config
from src.cloud.interfaces import ICloudPredictionService
from src.cloud.null_service import NullCloudPredictionService

logger = logging.getLogger(__name__)

_instance: ICloudPredictionService | None = None
_lock = threading.Lock()


def get_cloud_service() -> ICloudPredictionService:
    """Returns the process-wide cloud service singleton, creating it on first use."""
    global _instance

    if _instance is not None:
        return _instance

    with _lock:
        if _instance is not None:
            return _instance

        if not config.FIRESTORE_ENABLED:
            logger.info(
                "Firestore cloud integration is disabled (FIRESTORE_ENABLED=false). "
                "Predictions will only be stored locally in SQLite."
            )
            _instance = NullCloudPredictionService(reason="FIRESTORE_ENABLED is false")
            return _instance

        try:
            from src.cloud.firestore_service import FirestoreCloudPredictionService

            service = FirestoreCloudPredictionService()
            if not service.is_available():
                raise RuntimeError(
                    service._init_error or "Firestore client failed to initialize."
                )
            logger.info("Firestore cloud integration enabled and connected.")
            _instance = service
        except Exception as exc:
            logger.warning(
                f"Firestore cloud integration could not be enabled; falling back to "
                f"local-only storage. Reason: {exc}"
            )
            _instance = NullCloudPredictionService(reason=str(exc), status="unavailable")

        return _instance


def reset_cloud_service() -> None:
    """
    Clears the cached singleton so the next `get_cloud_service()` call
    re-evaluates configuration from scratch. Used by tests; not needed
    in normal operation.
    """
    global _instance
    with _lock:
        _instance = None
