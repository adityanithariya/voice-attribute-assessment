"""Prefetch public model weights for offline container/runtime execution.

Run during Docker build (or locally before setting HF_HUB_OFFLINE=1):
    python scripts/prefetch_models.py
"""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from silero_vad import load_silero_vad

DEFAULT_MODEL_REPO = "JaesungHuh/voice-gender-classifier"
DEFAULT_WEIGHTS_FILE = "model.safetensors"


def main() -> None:
    cache_dir = os.environ.get("HF_HOME")
    weights_path = hf_hub_download(
        repo_id=DEFAULT_MODEL_REPO,
        filename=DEFAULT_WEIGHTS_FILE,
        cache_dir=cache_dir,
    )
    print(f"Prefetched {DEFAULT_MODEL_REPO}/{DEFAULT_WEIGHTS_FILE} -> {weights_path} ({Path(weights_path).stat().st_size / 1e6:.2f} MB)")

    _ = load_silero_vad(onnx=True)
    print("Verified bundled Silero VAD ONNX weights")


if __name__ == "__main__":
    main()
