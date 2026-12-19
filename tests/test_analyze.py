"""A starter test. It will fail until you implement decoding + inference — that's
the point. Add your own (e.g. a known clip -> expected bracket, quality flagging on
a too-short/too-noisy clip). Good tests are part of the signal.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_healthz():
    assert client.get("/healthz").json()["ok"] is True


def test_analyze_returns_contract():
    # Replace this with a real sample clip (see samples/README.md).
    with open("samples/sample.wav", "rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert set(["contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"]) <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
