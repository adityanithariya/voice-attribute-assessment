"""Audio loading, decoding, and quality assessment helpers.

All decoding happens strictly in memory (io.BytesIO for soundfile, stdin/stdout
pipes for ffmpeg) so uploaded caller audio is never persisted to disk.
"""
from __future__ import annotations

import io
import logging
import math
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from silero_vad import get_speech_timestamps, load_silero_vad

logger = logging.getLogger(__name__)

TARGET_SR = 16000
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB safety cap
FFMPEG_TIMEOUT_SEC = 10


class AudioDecodeError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid audio waveform."""


@dataclass(frozen=True)
class AudioInfo:
    decoder: str  # "soundfile" | "ffmpeg"
    orig_sr: int | None
    orig_channels: int | None
    decode_ms: float


@dataclass(frozen=True)
class QualityReport:
    quality: str  # "good" | "degraded" | "insufficient"
    duration_sec: float
    active_speech_sec: float
    speech_ratio: float
    rms_dbfs: float
    speech_rms_dbfs: float
    snr_db: float
    clipping_ratio: float
    reason: str


@lru_cache(maxsize=1)
def _get_vad_model():
    """Load Silero VAD ONNX model once and reuse across requests."""
    torch.set_num_threads(1)
    return load_silero_vad(onnx=True)


def warmup_vad() -> None:
    """Eagerly load Silero VAD weights at startup to avoid first-request cold start."""
    _get_vad_model()


def _resample(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 waveform from `orig_sr` to `target_sr`."""
    if orig_sr == target_sr or wave.size == 0:
        return wave

    divisor = math.gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    if up > 1000 or down > 1000:
        frac = Fraction(target_sr, orig_sr).limit_denominator(500)
        up, down = frac.numerator, frac.denominator

    resampled = signal.resample_poly(wave, up, down)
    return resampled.astype(np.float32, copy=False)


def _decode_with_soundfile(
    raw: bytes, target_sr: int
) -> tuple[np.ndarray, int, int, int]:
    """Decode WAV/FLAC/OGG/AIFF in-memory via libsndfile."""
    with io.BytesIO(raw) as buf:
        data, orig_sr = sf.read(buf, dtype="float32", always_2d=True)

    if orig_sr <= 0 or data.size == 0:
        raise AudioDecodeError("Decoded waveform is empty")

    orig_channels = int(data.shape[1])
    wave = data.mean(axis=1) if orig_channels > 1 else data[:, 0]
    wave = np.asarray(wave, dtype=np.float32)

    if orig_sr != target_sr:
        wave = _resample(wave, orig_sr, target_sr)

    return wave, target_sr, int(orig_sr), orig_channels


def _decode_with_ffmpeg(raw: bytes, target_sr: int) -> tuple[np.ndarray, int]:
    """Decode compressed/browser formats (mp3, webm/opus, m4a, etc.) via pipes."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=raw,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SEC,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError("ffmpeg binary not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("ffmpeg decoding timed out") from exc

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AudioDecodeError(f"ffmpeg decode failed: {err or 'unknown error'}")

    pcm = proc.stdout
    if len(pcm) < 4:
        raise AudioDecodeError("ffmpeg produced empty audio")

    usable_bytes = len(pcm) - (len(pcm) % 4)
    wave = np.frombuffer(pcm[:usable_bytes], dtype="<f4").copy()
    if wave.size == 0:
        raise AudioDecodeError("ffmpeg produced zero samples")

    return wave, target_sr


def load_audio_with_info(
    raw: bytes, target_sr: int = TARGET_SR
) -> tuple[np.ndarray, int, AudioInfo]:
    """Decode raw bytes to a mono float32 waveform at `target_sr` with metadata."""
    if not raw:
        raise AudioDecodeError("Empty audio payload")
    if len(raw) > MAX_AUDIO_BYTES:
        raise AudioDecodeError(f"Audio payload exceeds {MAX_AUDIO_BYTES} bytes")
    if target_sr <= 0:
        raise ValueError("target_sr must be positive")

    t0 = time.perf_counter()
    decoder = "soundfile"
    orig_sr: int | None = None
    orig_channels: int | None = None

    try:
        wave, sr, orig_sr, orig_channels = _decode_with_soundfile(raw, target_sr)
    except Exception:
        decoder = "ffmpeg"
        wave, sr = _decode_with_ffmpeg(raw, target_sr)

    if not np.all(np.isfinite(wave)):
        wave = np.nan_to_num(wave, nan=0.0, posinf=1.0, neginf=-1.0)

    decode_ms = (time.perf_counter() - t0) * 1000.0
    info = AudioInfo(
        decoder=decoder,
        orig_sr=orig_sr,
        orig_channels=orig_channels,
        decode_ms=decode_ms,
    )
    return wave.astype(np.float32, copy=False), sr, info


def load_audio(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Decode raw bytes to a mono float32 waveform at `target_sr`."""
    wave, sr, _ = load_audio_with_info(raw, target_sr=target_sr)
    return wave, sr


def assess_quality_details(
    wave: np.ndarray, sr: int, orig_sr: int | None = None
) -> QualityReport:
    """Assess signal usability using duration, clipping, RMS, Silero VAD, and SNR."""
    if sr <= 0 or wave.size == 0:
        return QualityReport(
            quality="insufficient",
            duration_sec=0.0,
            active_speech_sec=0.0,
            speech_ratio=0.0,
            rms_dbfs=-120.0,
            speech_rms_dbfs=-120.0,
            snr_db=0.0,
            clipping_ratio=0.0,
            reason="empty_audio",
        )

    wave = np.asarray(wave, dtype=np.float32)
    if not np.all(np.isfinite(wave)):
        wave = np.nan_to_num(wave, nan=0.0, posinf=1.0, neginf=-1.0)

    duration_sec = float(wave.size / sr)
    clipping_ratio = float(np.mean(np.abs(wave) >= 0.99))

    wave_ac = wave - float(np.mean(wave))
    overall_rms = float(np.sqrt(np.mean(wave_ac**2)))
    rms_dbfs = float(20.0 * np.log10(overall_rms + 1e-12))

    if duration_sec < 0.5:
        return QualityReport(
            quality="insufficient",
            duration_sec=duration_sec,
            active_speech_sec=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            speech_rms_dbfs=rms_dbfs,
            snr_db=0.0,
            clipping_ratio=clipping_ratio,
            reason="too_short",
        )

    if overall_rms < 1e-4:
        return QualityReport(
            quality="insufficient",
            duration_sec=duration_sec,
            active_speech_sec=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            speech_rms_dbfs=rms_dbfs,
            snr_db=0.0,
            clipping_ratio=clipping_ratio,
            reason="silence",
        )

    if clipping_ratio > 0.05:
        return QualityReport(
            quality="insufficient",
            duration_sec=duration_sec,
            active_speech_sec=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            speech_rms_dbfs=rms_dbfs,
            snr_db=0.0,
            clipping_ratio=clipping_ratio,
            reason="heavy_clipping",
        )

    # Silero VAD supports 16000 Hz and 8000 Hz natively.
    vad_sr = sr if sr in (8000, 16000) else TARGET_SR
    vad_wave = wave_ac if vad_sr == sr else _resample(wave_ac, sr, vad_sr)

    vad_model = _get_vad_model()
    with torch.inference_mode():
        segments = get_speech_timestamps(
            torch.from_numpy(vad_wave),
            vad_model,
            sampling_rate=vad_sr,
            return_seconds=False,
        )

    speech_mask = np.zeros(vad_wave.size, dtype=bool)
    for seg in segments:
        speech_mask[seg["start"] : seg["end"]] = True

    active_samples = int(np.sum(speech_mask))
    active_speech_sec = float(active_samples / vad_sr)
    speech_ratio = float(active_samples / max(vad_wave.size, 1))

    if active_samples == 0:
        return QualityReport(
            quality="insufficient",
            duration_sec=duration_sec,
            active_speech_sec=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            speech_rms_dbfs=-120.0,
            snr_db=0.0,
            clipping_ratio=clipping_ratio,
            reason="no_speech_detected",
        )

    speech_rms = float(np.sqrt(np.mean(vad_wave[speech_mask] ** 2)))
    speech_rms_dbfs = float(20.0 * np.log10(speech_rms + 1e-12))

    # Estimate noise floor from non-speech regions (excluding exact digital zeros).
    non_speech = vad_wave[~speech_mask]
    non_speech_active = non_speech[np.abs(non_speech) > 1e-6]
    if non_speech_active.size >= int(0.05 * vad_sr):
        frame_len = max(int(0.020 * vad_sr), 32)
        n_frames = non_speech_active.size // frame_len
        if n_frames >= 3:
            trimmed = non_speech_active[: n_frames * frame_len].reshape(
                n_frames, frame_len
            )
            noise_rms = float(
                np.median(np.sqrt(np.mean(trimmed**2, axis=1) + 1e-18))
            )
        else:
            noise_rms = float(np.sqrt(np.mean(non_speech_active**2)))
        clean_speech_rms = math.sqrt(max(speech_rms**2 - noise_rms**2, 1e-18))
        snr_db = float(
            20.0 * np.log10((clean_speech_rms + 1e-12) / (noise_rms + 1e-12))
        )
    else:
        # Continuous speech without significant pauses.
        snr_db = 25.0

    # Decision rules.
    if active_speech_sec < 0.4 or (duration_sec >= 1.5 and speech_ratio < 0.08):
        quality, reason = "insufficient", "insufficient_speech"
    elif speech_rms < 1e-3:
        quality, reason = "insufficient", "too_quiet"
    elif snr_db < 3.0:
        quality, reason = "insufficient", "extreme_noise"
    elif active_speech_sec < 1.0 or duration_sec < 1.0:
        quality, reason = "degraded", "short_speech"
    elif snr_db < 12.0:
        quality, reason = "degraded", "noisy"
    elif clipping_ratio > 0.005:
        quality, reason = "degraded", "clipping"
    elif speech_rms < 0.01:
        quality, reason = "degraded", "quiet_speech"
    elif orig_sr is not None and orig_sr < 8000:
        quality, reason = "degraded", "low_sample_rate"
    else:
        quality, reason = "good", "ok"

    return QualityReport(
        quality=quality,
        duration_sec=duration_sec,
        active_speech_sec=active_speech_sec,
        speech_ratio=speech_ratio,
        rms_dbfs=rms_dbfs,
        speech_rms_dbfs=speech_rms_dbfs,
        snr_db=snr_db,
        clipping_ratio=clipping_ratio,
        reason=reason,
    )


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Return 'good' | 'degraded' | 'insufficient'."""
    return assess_quality_details(wave, sr).quality
