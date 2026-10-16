"""
src/cloud
---------
Dedicated cloud service layer that adds real cloud computing (Google
Cloud Firestore) on top of DeepShield's existing local SQLite prediction
history, without changing or removing anything about it.

Design (SOLID / clean architecture):

    app.py / cloud_api.py
            |
            |  depends only on the abstract interface (Dependency
            v  Inversion Principle) -- never on a concrete backend
    ICloudPredictionService  (interfaces.py)
            ^
            |  implemented by
            |
    +-------+--------------------+
    |                            |
    FirestoreCloudPredictionService   NullCloudPredictionService
    (firestore_service.py)            (null_service.py)
    - talks to real Firestore          - safe no-op fallback used
    - retry + backoff on every call       when Firestore is disabled,
    - never raises out of                 not installed, or fails to
      save_prediction()                   initialize

`factory.get_cloud_service()` is the single entry point the rest of the
app should use: it picks the right implementation based on
`src.config.FIRESTORE_ENABLED` and whether initialization actually
succeeds, and caches the result as a process-wide singleton.
"""

from src.cloud.factory import get_cloud_service
from src.cloud.interfaces import CloudPredictionRecord, ICloudPredictionService

__all__ = [
    "get_cloud_service",
    "CloudPredictionRecord",
    "ICloudPredictionService",
]
