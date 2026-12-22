"""POST /analyze — take caller audio, return estimated attributes.

The skeleton wires the request/response and timing; the real work is in audio.py
(decode + quality) and inference.py (your model). It returns the full contract so
the shape is stable even though only the attribute you implement will be populated.

Privacy: the uploaded bytes live only for the duration of the request — do not
persist them. All decoding (soundfile BytesIO and ffmpeg stdin/stdout pipes) and
inference happen strictly in memory.
"""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse

from app.audio import (
    AudioDecodeError,
    assess_quality_details,
    load_audio_with_info,
    warmup_vad,
)
from app.inference import Predictor
from app.models import AnalyzeResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("voice_attr")

UI_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(title="Caller Attribute Inference")
warmup_vad()
predictor = Predictor()


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(UI_INDEX)


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(audio: UploadFile = File(...)) -> AnalyzeResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())
    raw = await audio.read()

    try:
        wave, sr, info = load_audio_with_info(raw)
    except AudioDecodeError as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.warning(
            "analyze contact_id=%s quality=insufficient reason=decode_error detail=%s processing_ms=%d",
            contact_id,
            exc,
            elapsed_ms,
        )
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=elapsed_ms,
            audio_quality="insufficient",
        )

    report = assess_quality_details(wave, sr, orig_sr=info.orig_sr)

    if report.quality == "insufficient":
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "analyze contact_id=%s decoder=%s orig_sr=%s dur=%.2fs speech=%.2fs snr=%.1fdB quality=%s reason=%s processing_ms=%d",
            contact_id,
            info.decoder,
            info.orig_sr,
            report.duration_sec,
            report.active_speech_sec,
            report.snr_db,
            report.quality,
            report.reason,
            elapsed_ms,
        )
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=elapsed_ms,
            audio_quality=report.quality,
        )

    attrs = predictor.predict(wave, sr)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "analyze contact_id=%s decoder=%s orig_sr=%s dur=%.2fs speech=%.2fs snr=%.1fdB quality=%s reason=%s gender=%s(%.2f) processing_ms=%d",
        contact_id,
        info.decoder,
        info.orig_sr,
        report.duration_sec,
        report.active_speech_sec,
        report.snr_db,
        report.quality,
        report.reason,
        attrs["gender"].prediction,
        attrs["gender"].confidence,
        elapsed_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=elapsed_ms,
        audio_quality=report.quality,
    )
