"""Audio loading / decoding helpers.

The upload may be WAV, MP3, webm/opus (browser recordings), etc. You'll want to
decode to a mono waveform at a known sample rate and judge whether it's usable.
These are stubs — wire in librosa / soundfile / ffmpeg (or whatever you prefer).
"""
from __future__ import annotations

import numpy as np

TARGET_SR = 16000


def load_audio(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Decode raw bytes to a mono float32 waveform at `target_sr`.

    TODO: implement real decoding (handle mp3/webm/opus, resample, to mono).
    Right now it returns silence so the service boots.
    """
    raise NotImplementedError("decode the uploaded audio to a mono waveform")


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Return 'good' | 'degraded' | 'insufficient'.

    TODO: base this on duration, energy / SNR, clipping, etc. — so the API can be
    honest about low-confidence inputs instead of guessing.
    """
    return "insufficient"
