"""Inspect ONNX model I/O signatures and local LibriSpeech/FLEURS gender label counts.

Run with:
    .venv/bin/python scripts/inspect_onnx_models.py
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import onnxruntime as ort
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def inspect_onnx(repo_id: str, filename: str) -> None:
    path = hf_hub_download(repo_id=repo_id, filename=filename)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    print(f"=== {repo_id} ({filename}) -> {Path(path).stat().st_size / 1e6:.2f} MB ===")
    for inp in sess.get_inputs():
        print(f"  input:  name={inp.name!r} shape={inp.shape} type={inp.type}")
    for out in sess.get_outputs():
        print(f"  output: name={out.name!r} shape={out.shape} type={out.type}")


def inspect_datasets() -> None:
    # LibriSpeech dev-clean speakers
    speakers_file = ROOT / "samples/LibriSpeech/SPEAKERS.TXT"
    dev_clean_dir = ROOT / "samples/LibriSpeech/dev-clean"
    reader_gender: dict[str, str] = {}
    for line in speakers_file.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "dev-clean":
            reader_gender[parts[0]] = "male" if parts[1] == "M" else "female"

    libri_counts: Counter[str] = Counter()
    for reader_dir in dev_clean_dir.iterdir():
        if reader_dir.is_dir() and reader_dir.name in reader_gender:
            n_files = sum(1 for _ in reader_dir.glob("*/*.flac"))
            libri_counts[reader_gender[reader_dir.name]] += n_files
    print(f"\nLibriSpeech dev-clean speakers={len(reader_gender)} clips={dict(libri_counts)}")

    # FLEURS 5 languages
    fleurs_meta_root = ROOT / "samples/.cache/fleurs/metadata"
    for lang in ("en_us", "fr_fr", "hi_in", "ta_in", "ur_pk"):
        tsv = fleurs_meta_root / lang / "train.tsv"
        counts: Counter[str] = Counter()
        for line in tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 7:
                counts[parts[6].strip()] += 1
        print(f"FLEURS {lang}: {dict(counts)}")


if __name__ == "__main__":
    inspect_onnx("Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2", "onnx/model_quantized.onnx")
    inspect_onnx("prithivMLmods/Common-Voice-Gender-Detection-ONNX", "onnx/model_int8.onnx")
    inspect_datasets()
