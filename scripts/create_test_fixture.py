"""Extract a compact 2.5s CC-BY-4.0 LibriSpeech speech fixture for self-contained tests.

Run with:
    .venv/bin/python scripts/create_test_fixture.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "tests" / "fixtures" / "speech_sample.flac"


def main() -> None:
    flacs = sorted(glob.glob(str(ROOT / "samples/LibriSpeech/dev-clean/*/*/*.flac")))
    if not flacs:
        raise RuntimeError("No LibriSpeech dev-clean FLAC files found under samples/")

    wave, sr = sf.read(flacs[0], dtype="float32")
    # Take 2.5s starting at 0.5s to ensure active speech with natural pauses
    start = min(int(0.5 * sr), max(0, len(wave) - int(2.5 * sr)))
    clip = wave[start : start + int(2.5 * sr)]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sf.write(OUT_PATH, clip, sr, format="FLAC")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, {len(clip) / sr:.2f}s @ {sr} Hz)")


if __name__ == "__main__":
    main()
