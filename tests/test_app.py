from fastapi.testclient import TestClient

from app.main import app
from scripts.interface import MAX_CLIPS, creative_ai_clipper

client = TestClient(app)


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_readyz_reports_ffmpeg():
    r = client.get("/readyz")
    assert r.status_code in (200, 503)
    assert "ffmpeg" in r.json()


def test_metrics_exposed():
    client.get("/healthz")
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "shorts_http_requests_total" in r.text


def test_ui_served():
    r = client.get("/")
    assert r.status_code == 200


def test_clipper_without_input_returns_empty_slots():
    assert creative_ai_clipper(None, "", 3, 6) == [None] * MAX_CLIPS
