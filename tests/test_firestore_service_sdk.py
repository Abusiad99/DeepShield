"""
Integration-style tests for src/cloud/firestore_service.py that run the
REAL google-cloud-firestore client library (documents, transactions,
@transactional retry logic, ReadAfterWriteError checks, protobuf encoding)
with only the lowest network layer -- the generated gRPC API object --
replaced by a small in-memory fake. No credentials or network needed.

Why this matters: the earlier verification used a fake of the whole
firebase-admin SDK, which did not enforce Firestore's rule that every
read in a transaction must happen before any write. The real SDK raises
ReadAfterWriteError for that, which made every aggregate update fail
and -- because the whole upload was retried -- produced duplicate
prediction documents.
"""

import threading

import pytest

pytestmark = pytest.mark.integration

pytest.importorskip("firebase_admin", reason="firebase-admin not installed")
firestore_v1 = pytest.importorskip("google.cloud.firestore_v1")

from google.auth.credentials import AnonymousCredentials  # noqa: E402
from google.cloud.firestore_v1.types import document as document_types  # noqa: E402
from google.cloud.firestore_v1.types import firestore as firestore_types  # noqa: E402
from google.cloud.firestore_v1.types import write as write_types  # noqa: E402
from google.protobuf import timestamp_pb2  # noqa: E402

from src import config  # noqa: E402
from src.cloud.firestore_service import FirestoreCloudPredictionService  # noqa: E402
from src.cloud.interfaces import CloudPredictionRecord  # noqa: E402


class FakeFirestoreGapic:
    """Minimal in-memory stand-in for the generated Firestore gRPC client."""

    def __init__(self):
        self.documents = {}  # full document path -> Document proto
        self.fail_next_transaction_commits = 0
        self.commit_log = []

    @staticmethod
    def _now():
        return timestamp_pb2.Timestamp(seconds=1_700_000_000)

    def begin_transaction(self, request, metadata=None, **kwargs):
        return firestore_types.BeginTransactionResponse(transaction=b"fake-txn")

    def rollback(self, request, metadata=None, **kwargs):
        return None

    def batch_get_documents(self, request, metadata=None, **kwargs):
        for path in request["documents"]:
            if path in self.documents:
                yield firestore_types.BatchGetDocumentsResponse(
                    found=self.documents[path], read_time=self._now()
                )
            else:
                yield firestore_types.BatchGetDocumentsResponse(missing=path, read_time=self._now())

    def commit(self, request, metadata=None, **kwargs):
        in_transaction = bool(request.get("transaction"))
        if in_transaction and self.fail_next_transaction_commits > 0:
            self.fail_next_transaction_commits -= 1
            raise ConnectionError("simulated transient network failure")
        writes = request["writes"]
        for w in writes:
            pb = w._pb if hasattr(w, "_pb") else w
            if pb.WhichOneof("operation") == "update":
                self.documents[pb.update.name] = document_types.Document(
                    name=pb.update.name, fields=w.update.fields
                )
        self.commit_log.append({"transaction": in_transaction, "writes": len(writes)})
        return firestore_types.CommitResponse(
            write_results=[write_types.WriteResult() for _ in writes],
            commit_time=self._now(),
        )

    def docs_in(self, client, collection):
        prefix = f"{client._database_string}/documents/{collection}/"
        return {p: d for p, d in self.documents.items() if p.startswith(prefix)}


@pytest.fixture
def service_and_fake(monkeypatch):
    monkeypatch.setattr(config, "FIRESTORE_COLLECTION_PREDICTIONS", "predictions")
    monkeypatch.setattr(config, "FIRESTORE_MAX_RETRIES", 3)
    monkeypatch.setattr(config, "FIRESTORE_RETRY_BACKOFF_SECONDS", 0)

    client = firestore_v1.Client(project="deepshield-test", credentials=AnonymousCredentials())
    fake = FakeFirestoreGapic()
    client._firestore_api_internal = fake

    service = FirestoreCloudPredictionService.__new__(FirestoreCloudPredictionService)
    service._client = client
    service._init_error = None
    service._init_lock = threading.Lock()
    return service, fake, client


def _record(predicted_class="DDoS", should_alert=True, ts="2026-10-16T08:00:00+00:00"):
    return CloudPredictionRecord(
        filename="upload.csv",
        predicted_class=predicted_class,
        confidence=0.97,
        risk_score=97.0,
        should_alert=should_alert,
        timestamp=ts,
        probabilities={"DDoS": 0.97, "Normal": 0.03},
    )


def test_save_prediction_writes_document_and_aggregates(service_and_fake):
    service, fake, client = service_and_fake

    assert service.save_prediction(_record()) is True
    assert service.save_prediction(_record("Normal", should_alert=False)) is True

    assert len(fake.docs_in(client, "predictions")) == 2
    stats = service.get_statistics()
    assert stats == {
        "total_predictions": 2,
        "total_attacks": 1,
        "total_alerts": 1,
        "by_class": {"DDoS": 1, "Normal": 1},
    }
    daily = client.collection("daily_stats").document("2026-10-16").get().to_dict()
    assert daily["total"] == 2 and daily["attacks"] == 1


def test_retry_after_failed_aggregate_update_does_not_duplicate_prediction(service_and_fake):
    service, fake, client = service_and_fake
    fake.fail_next_transaction_commits = 1  # first aggregate commit fails, retry succeeds

    assert service.save_prediction(_record()) is True

    assert len(fake.docs_in(client, "predictions")) == 1  # same document re-written, no duplicate
    assert service.get_statistics()["total_predictions"] == 1


def test_permanent_failure_returns_false_and_never_raises(service_and_fake):
    service, fake, _client = service_and_fake
    fake.fail_next_transaction_commits = 100

    assert service.save_prediction(_record()) is False


def test_health_check_reports_connected(service_and_fake):
    service, _fake, _client = service_and_fake
    assert service.health_check()["status"] == "connected"
