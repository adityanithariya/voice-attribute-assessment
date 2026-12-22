"""Benchmark end-to-end pipeline (decode + Silero VAD quality + ECAPA-TDNN FP32) on 5s clips.

Run with:
    .venv/bin/python benchmark/benchmark_e2e.py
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
from app.inference import Predictor


def _to_wav_bytes(wave: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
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


def _bench_e2e(label: str, payloads: list[bytes], predictor: Predictor) -> None:
    dec_ms, vad_ms, inf_ms, tot_ms = [], [], [], []
    # Warmup
    w0, sr0, info0 = load_audio_with_info(payloads[0])
    assess_quality_details(w0, sr0, orig_sr=info0.orig_sr)
    predictor.predict(w0, sr0)

    for raw in payloads:
        t0 = time.perf_counter()
        w, sr, info = load_audio_with_info(raw)
        t1 = time.perf_counter()
        rep = assess_quality_details(w, sr, orig_sr=info.orig_sr)
        t2 = time.perf_counter()
        if rep.quality != "insufficient":
            predictor.predict(w, sr)
        t3 = time.perf_counter()
        dec_ms.append((t1 - t0) * 1000.0)
        vad_ms.append((t2 - t1) * 1000.0)
        inf_ms.append((t3 - t2) * 1000.0)
        tot_ms.append((t3 - t0) * 1000.0)

    print(
        f"{label:<18} decode_p50={np.median(dec_ms):5.2f}ms | "
        f"vad_p50={np.median(vad_ms):5.2f}ms | "
        f"infer_p50={np.median(inf_ms):5.2f}ms | "
        f"e2e_p50={np.median(tot_ms):5.2f}ms (p95={np.percentile(tot_ms, 95):5.2f}ms, max={max(tot_ms):5.2f}ms)"
    )


def main() -> None:
    t0 = time.perf_counter()
    warmup_vad()
    predictor = Predictor()
    print(f"Startup (Silero VAD + ECAPA-TDNN FP32): {(time.perf_counter() - t0) * 1000:.0f} ms\n")

    flacs = sorted(glob.glob(str(ROOT / "samples/LibriSpeech/dev-clean/*/*/*.flac")))[:15]
    clips_5s = []
    for p in flacs:
        w, _ = sf.read(p, dtype="float32")
        target_n = 5 * 16000
        if len(w) < target_n:
            w = np.tile(w, int(np.ceil(target_n / len(w))))
        clips_5s.append(w[:target_n])

    wav_payloads = [_to_wav_bytes(w) for w in clips_5s]
    mp3_payloads = [_ffmpeg_bytes(b, "mp3", "libmp3lame") for b in wav_payloads]
    webm_payloads = [_ffmpeg_bytes(b, "webm", "libopus") for b in wav_payloads]

    print("=== End-to-End 5-Second Latency Benchmark (15 clips) ===")
    _bench_e2e("WAV 16kHz (5s)", wav_payloads, predictor)
    _bench_e2e("MP3 (5s)", mp3_payloads, predictor)
    _bench_e2e("WebM/Opus (5s)", webm_payloads, predictor)


if __name__ == "__main__":
    main()
