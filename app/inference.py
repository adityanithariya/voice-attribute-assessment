"""The inference you implement.

Pick ONE attribute (gender / age_bracket / language) and make `predict` return a
real prediction + calibrated-ish confidence for it. Leave the others as "unknown".

Approach is up to you: a pretrained model (SpeechBrain, pyannote, a HF audio
classifier, Whisper for language), classic acoustic features (pitch/F0, formants,
spectral stats via librosa/openSMILE), or a hybrid. Explain your choice in the
README and to the AI as you build.
"""
from __future__ import annotations

import numpy as np

from app.models import Attribute


class Predictor:
    """Load your model/weights once here; reuse across requests."""

    def __init__(self) -> None:
        # TODO: load model weights / feature extractor once (not per request).
        pass

    def predict(self, wave: np.ndarray, sr: int) -> dict[str, Attribute]:
        """Return a dict with keys 'gender', 'age_bracket', 'language'.

        Implement the ONE you chose; leave the rest as Attribute() ('unknown').
        """
        # TODO: your real inference here.
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(),
        }
