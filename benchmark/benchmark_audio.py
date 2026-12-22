"""Benchmark decoding and Silero-VAD quality assessment latency and behavior.

Run with:
    .venv/bin/python benchmark/benchmark_audio.py
"""
from __future__ import annotations

import glob
import io
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio import assess_quality_details, load_audio_with_info, warmup_vad


def _to_bytes(wave: np.ndarray, sr: int, fmt: str, subtype: str | None = None, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    data = np.column_stack([wave] * channels) if channels > 1 else wave
    sf.write(buf, data, sr, format=fmt, subtype=subtype)
    return buf.getvalue()


def _ffmpeg_bytes(wav_bytes: bytes, fmt: str, codec: str) -> bytes:
    return subprocess.run(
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
    ).stdout


def _bench_format(name: str, payloads: list[bytes]) -> None:
    dec_ms, qual_ms, tot_ms = [], [], []
    # Warmup pass
    w0, sr0, info0 = load_audio_with_info(payloads[0])
    assess_quality_details(w0, sr0, orig_sr=info0.orig_sr)

    for raw in payloads:
        t0 = time.perf_counter()
        w, sr, info = load_audio_with_info(raw)
        t1 = time.perf_counter()
        assess_quality_details(w, sr, orig_sr=info.orig_sr)
        t2 = time.perf_counter()
        dec_ms.append((t1 - t0) * 1000.0)
        qual_ms.append((t2 - t1) * 1000.0)
        tot_ms.append((t2 - t0) * 1000.0)

    print(
        f"{name:<22} decoder={info.decoder:<9} "
        f"decode_p50={np.median(dec_ms):5.2f}ms (max={max(dec_ms):5.2f}ms) | "
        f"quality_p50={np.median(qual_ms):5.2f}ms (max={max(qual_ms):5.2f}ms) | "
        f"total_p50={np.median(tot_ms):5.2f}ms"
    )


def main() -> None:
    t_warm = time.perf_counter()
    warmup_vad()
    print(f"Silero VAD warmup: {(time.perf_counter() - t_warm) * 1000:.1f} ms\n")

    flacs = sorted(glob.glob(str(ROOT / "samples/LibriSpeech/dev-clean/*/*/*.flac")))[:10]
    if not flacs:
        raise RuntimeError("No LibriSpeech dev-clean FLAC files found under samples/")

    clips_5s = []
    for path in flacs:
        w, _ = sf.read(path, dtype="float32")
        target_n = 5 * 16000
        if len(w) < target_n:
            w = np.tile(w, int(np.ceil(target_n / len(w))))
        clips_5s.append(w[:target_n])

    wav16 = [_to_bytes(w, 16000, "WAV", "PCM_16") for w in clips_5s]
    flac16 = [_to_bytes(w, 16000, "FLAC") for w in clips_5s]
    wav48_stereo = [_to_bytes(np.repeat(w, 3), 48000, "WAV", "PCM_16", channels=2) for w in clips_5s]
    mp3 = [_ffmpeg_bytes(b, "mp3", "libmp3lame") for b in wav16]
    webm = [_ffmpeg_bytes(b, "webm", "libopus") for b in wav16]

    print("=== 5-Second Clip Latency Benchmark (10 LibriSpeech samples) ===")
    _bench_format("WAV 16kHz mono (5s)", wav16)
    _bench_format("FLAC 16kHz mono (5s)", flac16)
    _bench_format("WAV 48kHz stereo (5s)", wav48_stereo)
    _bench_format("MP3 (5s)", mp3)
    _bench_format("WebM/Opus (5s)", webm)

    print("\n=== Quality Assessment Checks ===")
    w_clean = clips_5s[0]
    sr = 16000
    rng = np.random.default_rng(42)
    sig_rms = float(np.sqrt(np.mean(w_clean[np.abs(w_clean) > 0.01] ** 2)))

    cases: list[tuple[str, np.ndarray]] = [("Clean speech", w_clean)]
    for target_snr in (15, 8, 2, -5):
        noise_rms = sig_rms / (10.0 ** (target_snr / 20.0))
        noisy = w_clean + rng.normal(0.0, noise_rms, size=w_clean.size).astype(np.float32)
        cases.append((f"Speech + noise ({target_snr} dB)", noisy))

    cases.extend(
        [
            ("Short 0.7s speech", w_clean[int(1.0 * sr) : int(1.7 * sr)]),
            ("Too short 0.3s", w_clean[int(1.0 * sr) : int(1.3 * sr)]),
            ("Pure white noise", rng.normal(0.0, 0.05, size=sr * 3).astype(np.float32)),
            ("Pure 440Hz tone", (0.2 * np.sin(2 * np.pi * 440 * np.arange(sr * 3) / sr)).astype(np.float32)),
            ("Heavy clipping", np.clip(w_clean * 15.0, -1.0, 1.0)),
            ("Digital silence", np.zeros(sr * 3, dtype=np.float32)),
        ]
    )

    for label, wave in cases:
        rep = assess_quality_details(wave, sr)
        print(
            f"{label:<26} -> {rep.quality:<12} reason={rep.reason:<20} "
            f"speech={rep.active_speech_sec:.2f}s snr={rep.snr_db:.1f}dB clip={rep.clipping_ratio:.3f}"
        )


if __name__ == "__main__":
    main()
