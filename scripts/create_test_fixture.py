"""Extract compact 2.5s CC-BY-4.0 LibriSpeech male & female fixtures for tests.

Run with:
    .venv/bin/python scripts/create_test_fixture.py
"""
from __future__ import annotations

from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "tests" / "fixtures"
SPEAKERS_FILE = ROOT / "samples/LibriSpeech/SPEAKERS.TXT"
DEV_CLEAN = ROOT / "samples/LibriSpeech/dev-clean"


def _save_clip(src: Path, out_path: Path) -> None:
    wave, sr = sf.read(src, dtype="float32")
    start = min(int(0.5 * sr), max(0, len(wave) - int(2.5 * sr)))
    clip = wave[start : start + int(2.5 * sr)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, clip, sr, format="FLAC")
    print(f"Wrote {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB, {len(clip) / sr:.2f}s) from {src.name}")


def main() -> None:
    reader_gender: dict[str, str] = {}
    for line in SPEAKERS_FILE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "dev-clean":
            reader_gender[parts[0]] = "male" if parts[1] == "M" else "female"

    female_src: Path | None = None
    for reader_dir in sorted(DEV_CLEAN.iterdir()):
        if reader_dir.is_dir() and reader_gender.get(reader_dir.name) == "female":
            flacs = sorted(reader_dir.glob("*/*.flac"))
            if flacs:
                female_src = flacs[0]
                break

    first_src = sorted(DEV_CLEAN.glob("*/*/*.flac"))[0]
    assert reader_gender[first_src.parts[-3]] == "male"
    assert female_src is not None
    _save_clip(first_src, FIXTURES_DIR / "speech_sample.flac")
    _save_clip(female_src, FIXTURES_DIR / "speech_female.flac")


if __name__ == "__main__":
    main()
