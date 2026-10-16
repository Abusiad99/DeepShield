"""
firestore_service.py
---------------------
Concrete Firestore-backed implementation of ICloudPredictionService.

Responsibilities:
    - Lazily initializes the Firebase Admin SDK / Firestore client from
      a service-account credentials file (never a hardcoded secret --
      see `config.FIRESTORE_CREDENTIALS_PATH`).
    - Uploads every prediction as a document in the configured
      collection (`config.FIRESTORE_COLLECTION_PREDICTIONS`).
    - Maintains running aggregate counters (`aggregates/summary`) and
      per-day counters (`daily_stats/{YYYY-MM-DD}`) inside a Firestore
      transaction on every write, so `/api/cloud/statistics` and
      `/api/cloud/analytics` are O(1) reads instead of scanning the
      whole collection.
    - Wraps every network call in `retry_with_backoff` so transient
      errors (timeouts, throttling) are retried with exponential
      backoff before being surfaced to the caller.
    - Never raises out of `save_prediction()` -- logs and returns False
      instead, so a Firestore outage can never fail a prediction
      request.

If the `firebase-admin` package isn't installed, or credentials are
missing/invalid, or the project is unreachable, `is_available()`
returns False and the factory (see factory.py) transparently falls
back to `NullCloudPredictionService`.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Optional

from src import config
from src.cloud.interfaces import CloudPredictionRecord, ICloudPredictionService
from src.cloud.retry import retry_with_backoff

logger = logging.getLogger(__name__)

_AGGREGATE_COLLECTION = "aggregates"
_AGGREGATE_DOC_ID = "summary"
_DAILY_COLLECTION = "daily_stats"


class FirestoreCloudPredictionService(ICloudPredictionService):
    """Firestore-backed cloud prediction store + lightweight analytics."""

    def __init__(self):
        self._client = None
        self._init_error: Optional[str] = None
        self._init_lock = threading.Lock()
        self._initialize()

    # ----------------------------------------------------------------
    # Initialization
    # ----------------------------------------------------------------
    def _initialize(self) -> None:
        """
        Initializes the Firebase Admin app + Firestore client exactly
        once per process. Any failure here (missing package, missing/
        invalid credentials file, bad project id, no network) is caught,
        logged, and recorded in `self._init_error` -- `is_available()`
        then reports False and the factory falls back gracefully.
        """
        with self._init_lock:
            if self._client is not None:
                return
            try:
                import firebase_admin
                from firebase_admin import credentials, firestore

                cred_path = config.FIRESTORE_CREDENTIALS_PATH
                if not cred_path:
                    raise RuntimeError(
                        "No Firestore credentials configured. Set "
                        "FIRESTORE_CREDENTIALS_PATH (or FIREBASE_CREDENTIALS_PATH) "
                        "in .env to the path of a service-account JSON key file."
                    )

                if not firebase_admin._apps:
                    cred = credentials.Certificate(cred_path)
                    init_kwargs = {}
                    if config.FIRESTORE_PROJECT_ID:
                        init_kwargs["projectId"] = config.FIRESTORE_PROJECT_ID
                    firebase_admin.initialize_app(cred, init_kwargs or None)

                self._client = firestore.client()
                logger.info(
                    f"Firestore client initialized "
                    f"(collection='{config.FIRESTORE_COLLECTION_PREDICTIONS}')."
                )
            except ImportError:
                self._init_error = (
                    "'firebase-admin' is not installed. Run "
                    "'pip install firebase-admin' to enable Firestore integration."
                )
                logger.warning(self._init_error)
            except Exception as exc:
                self._init_error = f"Failed to initialize Firestore client: {exc}"
                logger.warning(self._init_error)

    def is_available(self) -> bool:
        return self._client is not None

    def _require_client(self):
        if self._client is None:
            raise RuntimeError(self._init_error or "Firestore client is not initialized.")
        return self._client

    @property
    def _retry_kwargs(self) -> dict:
        return dict(
            max_retries=config.FIRESTORE_MAX_RETRIES,
            backoff_seconds=config.FIRESTORE_RETRY_BACKOFF_SECONDS,
            exceptions=(Exception,),
        )

    # ----------------------------------------------------------------
    # Writes
    # ----------------------------------------------------------------
    def save_prediction(self, record: CloudPredictionRecord) -> bool:
        try:
            client = self._require_client()
        except Exception as exc:
            logger.warning(f"Cloud upload skipped for '{record.filename}': {exc}")
            return False

        # The document id is generated ONCE, outside the retried function, so
        # a retry after a partial failure (e.g. the document was written but
        # the aggregate transaction failed) overwrites the same document
        # instead of creating a duplicate prediction on every attempt.
        doc_ref = client.collection(config.FIRESTORE_COLLECTION_PREDICTIONS).document()

        @retry_with_backoff(**self._retry_kwargs)
        def _write() -> bool:
            from firebase_admin import firestore as fb_firestore

            doc_ref.set(
                {
                    "filename": record.filename,
                    "predicted_class": record.predicted_class,
                    "confidence": record.confidence,
                    "risk_score": record.risk_score,
                    "should_alert": record.should_alert,
                    "timestamp": record.timestamp,
                    "probabilities": record.probabilities or {},
                    "created_at": fb_firestore.SERVER_TIMESTAMP,
                }
            )
            self._update_aggregates(client, record)
            return True

        try:
            result = _write()
            logger.info(
                f"Uploaded prediction for '{record.filename}' to Firestore "
                f"({record.predicted_class}, risk_score={record.risk_score})."
            )
            return result
        except Exception as exc:
            logger.error(
                f"Failed to upload prediction for '{record.filename}' to Firestore "
                f"after retries: {exc}"
            )
            return False

    def _update_aggregates(self, client, record: CloudPredictionRecord) -> None:
        """
        Updates the running totals + per-day counters inside a single
        Firestore transaction, so concurrent uploads never lose an
        increment (unlike a naive read-then-write from two requests).

        Firestore requires ALL reads in a transaction to happen before any
        write (the SDK raises ReadAfterWriteError otherwise), so both
        documents are read first and both writes are queued afterwards.
        """
        from firebase_admin import firestore as fb_firestore

        agg_ref = client.collection(_AGGREGATE_COLLECTION).document(_AGGREGATE_DOC_ID)
        day_key = (
            record.timestamp[:10]
            if record.timestamp
            else datetime.now(timezone.utc).strftime("%Y-%m-%d")
        )
        daily_ref = client.collection(_DAILY_COLLECTION).document(day_key)

        transaction = client.transaction()

        @fb_firestore.transactional
        def _txn(txn):
            # --- reads (must all come before any write) ---
            agg_snapshot = agg_ref.get(transaction=txn)
            agg_data = agg_snapshot.to_dict() or {}
            daily_snapshot = daily_ref.get(transaction=txn)
            daily_data = daily_snapshot.to_dict() or {}

            # --- writes ---
            total = agg_data.get("total_predictions", 0) + 1
            is_attack = record.predicted_class != "Normal"
            attacks = agg_data.get("total_attacks", 0) + (1 if is_attack else 0)
            alerts_count = agg_data.get("total_alerts", 0) + (
                1 if record.should_alert else 0
            )
            by_class = dict(agg_data.get("by_class", {}))
            by_class[record.predicted_class] = by_class.get(record.predicted_class, 0) + 1

            txn.set(
                agg_ref,
                {
                    "total_predictions": total,
                    "total_attacks": attacks,
                    "total_alerts": alerts_count,
                    "by_class": by_class,
                    "updated_at": fb_firestore.SERVER_TIMESTAMP,
                },
            )

            daily_total = daily_data.get("total", 0) + 1
            daily_attacks = daily_data.get("attacks", 0) + (1 if is_attack else 0)

            txn.set(
                daily_ref,
                {
                    "date": day_key,
                    "total": daily_total,
                    "attacks": daily_attacks,
                    "updated_at": fb_firestore.SERVER_TIMESTAMP,
                },
            )

        _txn(transaction)

    # ----------------------------------------------------------------
    # Reads
    # ----------------------------------------------------------------
    def get_history(
        self,
        limit: int = 50,
        predicted_class: Optional[str] = None,
        min_risk_score: Optional[float] = None,
        max_risk_score: Optional[float] = None,
    ) -> list[dict]:
        client = self._require_client()

        @retry_with_backoff(**self._retry_kwargs)
        def _query() -> list[dict]:
            from firebase_admin import firestore as fb_firestore

            query = client.collection(config.FIRESTORE_COLLECTION_PREDICTIONS)
            if predicted_class:
                query = query.where("predicted_class", "==", predicted_class)
            if min_risk_score is not None:
                query = query.where("risk_score", ">=", min_risk_score)
            if max_risk_score is not None:
                query = query.where("risk_score", "<=", max_risk_score)
            query = query.order_by(
                "timestamp", direction=fb_firestore.Query.DESCENDING
            ).limit(limit)

            results = []
            for doc in query.stream():
                item = doc.to_dict()
                item["id"] = doc.id
                results.append(item)
            return results

        return _query()

    def get_statistics(self) -> dict:
        client = self._require_client()

        @retry_with_backoff(**self._retry_kwargs)
        def _read() -> dict:
            snapshot = client.collection(_AGGREGATE_COLLECTION).document(
                _AGGREGATE_DOC_ID
            ).get()
            data = snapshot.to_dict() or {}
            return {
                "total_predictions": data.get("total_predictions", 0),
                "total_attacks": data.get("total_attacks", 0),
                "total_alerts": data.get("total_alerts", 0),
                "by_class": data.get("by_class", {}),
            }

        return _read()

    def get_analytics(self, days: int = 7) -> dict:
        client = self._require_client()

        @retry_with_backoff(**self._retry_kwargs)
        def _read() -> dict:
            from firebase_admin import firestore as fb_firestore

            query = (
                client.collection(_DAILY_COLLECTION)
                .order_by("date", direction=fb_firestore.Query.DESCENDING)
                .limit(days)
            )
            daily = [doc.to_dict() for doc in query.stream()]
            daily.sort(key=lambda d: d.get("date", ""))

            stats = self.get_statistics()
            return {
                "daily": daily,
                "by_class": stats.get("by_class", {}),
                "total_predictions": stats.get("total_predictions", 0),
            }

        return _read()

    def health_check(self) -> dict:
        if not self.is_available():
            return {
                "status": "unavailable",
                "backend": "firestore",
                "detail": self._init_error,
            }
        try:

            @retry_with_backoff(max_retries=1, backoff_seconds=0.5, exceptions=(Exception,))
            def _ping() -> bool:
                self._client.collection(_AGGREGATE_COLLECTION).document(
                    _AGGREGATE_DOC_ID
                ).get()
                return True

            _ping()
            return {"status": "connected", "backend": "firestore", "detail": None}
        except Exception as exc:
            logger.error(f"Firestore health check failed: {exc}")
            return {"status": "error", "backend": "firestore", "detail": str(exc)}
