"""API tests with a stub encoder (no wav2vec2 download needed). Run from the repo root:
    pytest services/api/tests
"""
import io
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

os.environ["VOICEGUARD_NO_AUTOLOAD"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from app.detector import Detector  # noqa: E402
from app.main import create_app  # noqa: E402

MODELS = Path(__file__).resolve().parents[3] / "models"
EXPECTED = {"v1", "v2", "v3", "ablations/e3_piper_k150", "ablations/e3_piper_k472", "ablations/e3_kokoro_k472"}


class StubEncoder:
    """Returns a fixed 768-d vector, so scores are deterministic."""

    def __init__(self, value: float = 0.0):
        self.value = value

    def __call__(self, x):
        assert x.shape == (64_000,)
        return np.full(768, self.value, dtype=np.float32)


def wav_bytes(seconds=3.0, sr=16_000, silent=False):
    t = np.arange(int(seconds * sr)) / sr
    x = np.zeros_like(t) if silent else 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


@pytest.fixture(scope="module")
def det():
    return Detector(MODELS, encoder=StubEncoder())


@pytest.fixture(scope="module")
def client(det):
    return TestClient(create_app(det, with_ui=False))


def post(client, data, **params):
    return client.post("/v1/predict", params=params, files={"file": ("a.wav", data, "audio/wav")})


def test_all_models_discovered(det):
    assert set(det.heads) == EXPECTED
    assert det.default_model == "v1"


def test_healthz_and_models(client):
    assert client.get("/healthz").json()["models_loaded"] == len(EXPECTED)
    ids = {m["model_id"] for m in client.get("/v1/models").json()["models"]}
    assert ids == EXPECTED


def test_predict_default_schema(client):
    r = post(client, wav_bytes())
    assert r.status_code == 200, r.text
    j = r.json()
    for k in ["request_id", "model_id", "model_version", "p_spoof", "score", "decision", "threshold", "latency_ms"]:
        assert k in j
    assert j["model_id"] == "v1" and j["decision"] in {"real", "fake", "uncertain"}


def test_predict_each_model_uses_its_own_threshold(client, det):
    for mid in EXPECTED:
        j = post(client, wav_bytes(), model=mid).json()
        assert j["model_id"] == mid
        assert j["threshold"] == pytest.approx(det.heads[mid].threshold)


def test_predict_all(client):
    j = post(client, wav_bytes(), model="all").json()
    assert {p["model_id"] for p in j["predictions"]} == EXPECTED


def test_unknown_model(client):
    assert post(client, wav_bytes(), model="v9").status_code == 404


def test_resampling_any_rate(client):
    assert post(client, wav_bytes(sr=44_100)).status_code == 200


def test_rejects_long_silent_and_garbage(client):
    assert post(client, wav_bytes(seconds=31)).status_code == 422
    assert post(client, wav_bytes(silent=True)).status_code == 422
    assert post(client, b"not audio").status_code == 422


def test_threshold_decisions():
    d = Detector(MODELS, encoder=StubEncoder(), uncertain_margin=1.0)
    h = d.heads["v1"]
    assert d.decide(h, h.threshold) == "fake"
    assert d.decide(h, h.threshold - 0.5) == "uncertain"
    assert d.decide(h, h.threshold - 1.5) == "real"
