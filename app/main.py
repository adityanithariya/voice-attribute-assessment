"""POST /analyze — take caller audio, return estimated attributes.

The skeleton wires the request/response and timing; the real work is in audio.py
(decode + quality) and inference.py (your model). It returns the full contract so
the shape is stable even though only the attribute you implement will be populated.

Privacy: the uploaded bytes live only for the duration of the request — do not
persist them. (Document how you guarantee this in your README.)
"""
from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, File, UploadFile

from app.audio import assess_quality, load_audio
from app.inference import Predictor
from app.models import AnalyzeResponse

app = FastAPI(title="Caller Attribute Inference")
predictor = Predictor()


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(audio: UploadFile = File(...)) -> AnalyzeResponse:
    t0 = time.perf_counter()
    raw = await audio.read()

    # TODO: decode + quality-check (see audio.py). Handle failures gracefully —
    # a bad upload should return audio_quality="insufficient", not a 500.
    wave, sr = load_audio(raw)
    quality = assess_quality(wave, sr)

    attrs = predictor.predict(wave, sr)

    return AnalyzeResponse(
        contact_id=str(uuid.uuid4()),
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=int((time.perf_counter() - t0) * 1000),
        audio_quality=quality,
    )
