"""Tests for audio ingestion, Silero VAD quality assessment, and /analyze API contract."""
from __future__ import annotations

import io
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.audio import (
    AudioDecodeError,
    TARGET_SR,
    assess_quality_details,
    load_audio_with_info,
)
from app.inference import Predictor
from app.main import app, predictor

client = TestClient(app)
FIXTURE_SPEECH = Path(__file__).resolve().parent / "fixtures" / "speech_sample.flac"
FIXTURE_FEMALE = Path(__file__).resolve().parent / "fixtures" / "speech_female.flac"


def _load_sample_speech() -> tuple[np.ndarray, int]:
    """Load the 2.5s CC-BY-4.0 LibriSpeech speech fixture."""
    wave, sr = sf.read(FIXTURE_SPEECH, dtype="float32")
    return np.asarray(wave, dtype=np.float32), int(sr)


def _to_wav_bytes(wave: np.ndarray, sr: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    data = np.column_stack([wave] * channels) if channels > 1 else wave
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _transcode_via_ffmpeg(wav_bytes: bytes, fmt: str, codec: str) -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-acodec",
            codec,
            "-f",
            fmt,
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def test_healthz():
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_ui_index_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "/analyze" in res.text
    assert "Voice Rings" in res.text
    assert "HttpTransport" in res.text
    assert "WebSocketTransport" in res.text
    assert "AudioCapture" in res.text
    assert "createAnalyser" in res.text
    assert "CHUNK_DURATION_MS = 5000" in res.text


def test_load_audio_soundfile_resamples_and_downmixes():
    wave_16k, _ = _load_sample_speech()
    # Upsample to 48kHz stereo WAV to verify downmix + resample back to 16kHz mono
    wave_48k = np.repeat(wave_16k, 3)
    raw = _to_wav_bytes(wave_48k, sr=48000, channels=2)

    wave, sr, info = load_audio_with_info(raw)
    assert info.decoder == "soundfile"
    assert info.orig_sr == 48000
    assert info.orig_channels == 2
    assert sr == TARGET_SR
    assert wave.ndim == 1
    assert wave.dtype == np.float32
    assert abs(wave.size - wave_16k.size) <= 10


@pytest.mark.parametrize(
    "fmt,codec,expected_decoder",
    [
        ("mp3", "libmp3lame", None),
        ("webm", "libopus", "ffmpeg"),
    ],
)
def test_load_audio_compressed_formats(fmt: str, codec: str, expected_decoder: str | None):
    wave_16k, sr = _load_sample_speech()
    wav_bytes = _to_wav_bytes(wave_16k, sr=sr)
    encoded = _transcode_via_ffmpeg(wav_bytes, fmt=fmt, codec=codec)

    wave, out_sr, info = load_audio_with_info(encoded)
    assert out_sr == TARGET_SR
    assert wave.ndim == 1
    assert wave.size > TARGET_SR * 1.5
    if expected_decoder:
        assert info.decoder == expected_decoder
    assert assess_quality_details(wave, out_sr).quality == "good"


def test_load_audio_rejects_empty_and_corrupt():
    with pytest.raises(AudioDecodeError):
        load_audio_with_info(b"")
    with pytest.raises(AudioDecodeError):
        load_audio_with_info(b"not valid audio bytes at all")


def test_quality_assessment_classifications():
    clean, sr = _load_sample_speech()
    assert assess_quality_details(clean, sr).quality == "good"

    # Moderate noise (~8 dB SNR) -> degraded
    rng = np.random.default_rng(123)
    sig_rms = float(np.sqrt(np.mean(clean[np.abs(clean) > 0.01] ** 2)))
    noise_8db = rng.normal(0, sig_rms / (10 ** (8.0 / 20.0)), size=clean.size).astype(
        np.float32
    )
    assert assess_quality_details(clean + noise_8db, sr).quality == "degraded"

    # Short speech (~0.7s active window) -> degraded
    short = clean[int(0.5 * sr) : int(1.2 * sr)]
    assert assess_quality_details(short, sr).quality == "degraded"

    # Insufficient cases: too short, silence, pure white noise, pure 440Hz tone, heavy clipping
    assert assess_quality_details(clean[: int(0.3 * sr)], sr).quality == "insufficient"
    assert assess_quality_details(np.zeros(sr * 2, dtype=np.float32), sr).quality == "insufficient"
    assert (
        assess_quality_details(
            rng.normal(0, 0.05, size=sr * 2).astype(np.float32), sr
        ).quality
        == "insufficient"
    )
    tone = (0.2 * np.sin(2 * np.pi * 440.0 * np.arange(sr * 2) / sr)).astype(np.float32)
    assert assess_quality_details(tone, sr).quality == "insufficient"
    clipped = np.clip(clean * 25.0, -1.0, 1.0)
    assert assess_quality_details(clipped, sr).quality == "insufficient"


def test_analyze_returns_contract_on_good_and_bad_uploads():
    raw = FIXTURE_SPEECH.read_bytes()
    res = client.post("/analyze", files={"audio": ("speech_sample.flac", raw, "audio/flac")})
    assert res.status_code == 200
    body = res.json()
    assert {
        "contact_id",
        "gender",
        "age_bracket",
        "language",
        "processing_ms",
        "audio_quality",
    } <= body.keys()
    uuid.UUID(body["contact_id"])
    assert body["audio_quality"] == "good"
    assert body["gender"]["prediction"] == "male"
    assert 0.6 <= body["gender"]["confidence"] <= 1.0
    assert body["age_bracket"]["prediction"] == "unknown"
    assert body["language"]["prediction"] == "unknown"
    assert body["processing_ms"] >= 0

    # Bad bytes must return 200 with audio_quality='insufficient', not 500
    bad_res = client.post(
        "/analyze", files={"audio": ("corrupt.webm", b"corrupt-bytes", "audio/webm")}
    )
    assert bad_res.status_code == 200
    assert bad_res.json()["audio_quality"] == "insufficient"
    assert bad_res.json()["gender"]["prediction"] == "unknown"


def test_analyze_predicts_female_fixture():
    raw = FIXTURE_FEMALE.read_bytes()
    res = client.post("/analyze", files={"audio": ("speech_female.flac", raw, "audio/flac")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "good"
    assert body["gender"]["prediction"] == "female"
    assert 0.6 <= body["gender"]["confidence"] <= 1.0


def test_predictor_handles_resampling_and_unknown_threshold():
    wave, sr = _load_sample_speech()
    # Downsample to 8kHz to test Predictor internal resampling path
    wave_8k = wave[::2]
    res_8k = predictor.predict(wave_8k, 8000)
    assert res_8k["gender"].prediction == "male"
    assert res_8k["gender"].confidence >= 0.6

    # Confidence threshold fallback to 'unknown'
    strict = Predictor(unknown_threshold=1.01)
    res_strict = strict.predict(wave, sr)
    assert res_strict["gender"].prediction == "unknown"
    assert 0.5 <= res_strict["gender"].confidence <= 1.0


def test_predictor_loads_offline_and_applies_temperature(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    wave, sr = _load_sample_speech()
    offline_pred = Predictor()
    uncalibrated = Predictor(temperature=1.0)
    res_cal = offline_pred.predict(wave, sr)["gender"]
    res_raw = uncalibrated.predict(wave, sr)["gender"]
    assert res_cal.prediction == "male"
    assert res_cal.confidence <= res_raw.confidence

