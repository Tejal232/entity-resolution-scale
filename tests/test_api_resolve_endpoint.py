import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from entity_resolution.api import app  # noqa: E402

client = TestClient(app)


def test_health_reports_version() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_resolve_groups_duplicate_customers_into_one_cluster() -> None:
    payload = {
        "records": [
            {"record_id": "1", "fields": {"name": "James Smith"}},
            {"record_id": "2", "fields": {"name": "Jemse Smith"}},
            {"record_id": "3", "fields": {"name": "Zara Kim Nguyen"}},
        ]
    }
    r = client.post("/resolve", json=payload)
    assert r.status_code == 200
    body = r.json()
    joined = {frozenset(c) for c in body["clusters"]}
    assert frozenset(("1", "2")) in joined
    assert len(body["clusters"]) == 2


def test_resolve_rejects_empty_batch_ids() -> None:
    r = client.post("/resolve", json={"records": [{"record_id": "", "fields": {}}]})
    assert r.status_code == 422


def test_drift_status_reports_unarmed_before_first_validated_run() -> None:
    r = client.get("/drift/status")
    assert r.status_code == 200
    assert r.json()["status"] in {"no_reference_window", "armed"}
