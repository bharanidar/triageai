import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIAGEAI_DB_PATH", str(tmp_path / "test.db"))
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_fallback_without_key(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["mode"] == "fallback"


def test_create_approve_flow(client):
    created = client.post("/tickets", json={
        "text": "I was charged twice for one order, please check "
                "the billing. It has been 3 days.",
        "customer_name": "Test User",
    })
    assert created.status_code == 201
    ticket = created.json()
    assert ticket["status"] == "pending_approval"
    assert ticket["category"] == "Billing"
    assert ticket["mode"] == "fallback"
    assert ticket["draft_reply"]

    fetched = client.get(f"/tickets/{ticket['id']}")
    assert fetched.status_code == 200

    listed = client.get("/tickets", params={"status": "pending_approval"})
    assert any(t["id"] == ticket["id"] for t in listed.json())

    approved = client.post(
        f"/tickets/{ticket['id']}/approve",
        json={"edited_reply": "Sorry for the trouble. Our team will "
                              "review the charge and follow up."})
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"
    assert approved.json()["final_reply"].startswith("Sorry")

    # Approving twice is a conflict, not a silent success.
    again = client.post(f"/tickets/{ticket['id']}/approve", json={})
    assert again.status_code == 409


def test_reject_flow(client):
    created = client.post("/tickets", json={
        "text": "Just wondering about store hours on Sunday. No rush."})
    ticket = created.json()
    rejected = client.post(f"/tickets/{ticket['id']}/reject")
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"


def test_approve_rejects_promising_reply(client):
    created = client.post("/tickets", json={
        "text": "My refund is stuck for 9 days, please check."})
    ticket = created.json()
    response = client.post(
        f"/tickets/{ticket['id']}/approve",
        json={"edited_reply": "We will refund you in full by tomorrow."})
    assert response.status_code == 422


def test_missing_ticket_404(client):
    assert client.get("/tickets/999999").status_code == 404
    assert client.post("/tickets/999999/reject").status_code == 404


def test_invalid_status_filter_422(client):
    assert client.get("/tickets", params={"status": "bogus"}).status_code == 422
