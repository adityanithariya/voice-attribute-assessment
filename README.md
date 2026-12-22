# Caller Attribute Inference — Dialflo Engineering Assessment

Thanks for taking the time. This is a **hands-on, AI-assisted build**.

---

## Background

To personalize a voice AI call, our agents need to infer **caller attributes from audio alone**, with no prior data about the contact. Your task is a backend service that takes caller audio and returns an estimated attribute, with a confidence score.

## Your task

**Pick ONE** of these to implement well:

1. **Gender** — `male | female | unknown`
2. **Age bracket** — `18-30 | 31-45 | 46-60 | 60+ | unknown`
3. **Language / accent** — best-effort language or accent of the speaker

Build a service around the attribute you chose:

- **Task 1 — Audio ingestion.** Accept audio over HTTP (`multipart` upload is fine). Handle real-world conditions: noisy environments, compressed codecs.
- **Task 2 — Inference.** Estimate your chosen attribute from the audio. Any approach: a pretrained model, acoustic feature extraction, or a hybrid pipeline. Reason about your choice.
- **Task 3 — API.** Expose a clean `POST /analyze` returning the contract below, with a confidence score and an `audio_quality` flag. Low-latency enough for real-time calls.
- **Task 4 — A simple UI.** A small page where someone can **record or upload audio and see the prediction + confidence**. Wire it front-to-back. Keep it minimal — function over polish.
- **Task 5 — Reliability & ops.** Fail gracefully, add basic logging/timing, and containerize (`docker compose up` should work with only public model weights).

### API contract

`POST /analyze` — multipart audio upload. Return the attribute you implemented; leave the others as `"unknown"`.

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.87 },
  "age_bracket": { "prediction": "18-30|31-45|46-60|60+|unknown", "confidence": 0.63 },
  "language":    { "prediction": "en|hi|...|unknown", "confidence": 0.5 },
  "processing_ms": 142,
  "audio_quality": "good|degraded|insufficient"
}
```

## Constraints & considerations

**Time:** up to **6 hours**\
· **AI:** [Gemini CLI](https://github.com/google-gemini/gemini-cli) routed through a key we give you (see [SETUP.md](https://github.com/digicrowapp/voice-attribute-assessment/blob/main/SETUP.md)).\
Use it however you'd actually work.

- **Real-world audio** — calls have background, road, and environmental noise. Degrade gracefully and surface `audio_quality` rather than silently returning garbage.
- **Latency** — aim for end-to-end inference under **500ms** on a 5-second chunk.
- **Privacy** — treat audio as PII; don't persist it beyond the request. Note how you ensure that.
- **Portability** — runs via `docker compose up` with no external deps beyond public model weights.

## Bonus

- **Real-time streaming** — a WebSocket endpoint emitting progressive predictions as chunks arrive.
- **A second attribute** — add one of the other two.
- **Eval harness** — a script that runs your model against a public dataset (e.g. Mozilla Common Voice) and prints accuracy + confidence calibration.

## Submitting your work

Reply to your invitation email with the repo link and we'll get back to you.

## What's here

```
app/
  main.py        FastAPI skeleton — POST /analyze returning the contract (stubbed)
  inference.py   predict() — IMPLEMENT your chosen attribute here
  audio.py       audio loading/decoding helpers (stubs)
tests/
  test_analyze.py  a stub test to extend
samples/
  README.md      how to grab a sample audio clip (we don't ship audio)
Dockerfile, docker-compose.yml, pyproject.toml, uv.lock
```

## Running it

```bash
uv sync
uv run uvicorn app.main:app --reload       # on :8000
# then POST an audio file to /analyze, and build your UI against it
```

## Suggested tools

`pyannote.audio` · `SpeechBrain` · `openSMILE` · `librosa` · `Whisper` · `FastAPI` · `ffmpeg` · Mozilla Common Voice · VoxCeleb — but use anything you like.

## A note

**Use the provided key** (see `SETUP.md`) for your AI usage.

Good luck, and have fun with it.

---

# Implementation

For full benchmark tables, model evaluations, and chronological decision logs, see [`CHANGELOG.md`](CHANGELOG.md).

## Request Flow (`POST /analyze`)

1. **In-Memory Audio Ingestion (`app/audio.py`)**
   - **Decode & Resample:** `load_audio_with_info()` reads uploaded bytes strictly in RAM (`soundfile` via `io.BytesIO` for WAV/FLAC/OGG/MP3 in ~0.15–3 ms, falling back to `ffmpeg` via `pipe:0`/`pipe:1` for browser `webm/opus` or `m4a` in ~32 ms), downmixes to mono, and resamples to 16 kHz (`scipy.signal.resample_poly`).
   - **Known caveat:** Upsampling 8 kHz telephony audio to 16 kHz does not recover frequencies above 4 kHz; `orig_sr` is logged for visibility.
   - **Graceful errors:** Empty/corrupt uploads raise `AudioDecodeError`, handled in `app/main.py` as HTTP `200` with `audio_quality="insufficient"` rather than `500`.

2. **Signal Quality & VAD (`app/audio.py`)**
   - **Checks:** Duration (`>= 0.5s`), DC-removed RMS, clipping ratio, **Silero VAD** (`onnx=True` via `onnxruntime`, warmed up at startup via `warmup_vad()`), and non-speech frame-median SNR (with noise-power subtraction).
   - **Why Silero VAD:** Chosen over custom DSP heuristics and WebRTC VAD to avoid brittle hand-tuned thresholds while reliably rejecting white noise and steady tones (~12 ms p50 on 5s audio; see [`CHANGELOG.md`](CHANGELOG.md)).
   - **Degradation:** Clips flagged `insufficient` short-circuit inference and return `"unknown"` attributes.

3. **Gender Inference (`app/inference.py`)**
   - **Model:** [`JaesungHuh/voice-gender-classifier`](https://huggingface.co/JaesungHuh/voice-gender-classifier) — ECAPA-TDNN (`C=1024`, ~61.9 MB FP32, MIT license, trained on VoxCeleb2 with MUSAN/RIR augmentation; zero overlap with LibriSpeech or FLEURS).
   - **Why ECAPA-TDNN FP32:** Benchmarked 3 candidates on **500 `<=5s` chunks** across LibriSpeech + 5 FLEURS languages (`en_us`, `fr_fr`, `hi_in`, `ta_in`, `ur_pk`). ECAPA-TDNN reached **95.6–95.8% accuracy** (vs 93.6% for Wav2Vec2-Base), with FP32 delivering **22.8 ms p50** CPU latency (vs 47.6 ms INT8 ONNX and 177.0 ms Wav2Vec2; see [`CHANGELOG.md`](CHANGELOG.md)).
   - **Calibrated Confidence:** Softmax logits are scaled by **`T* = 1.1120`** (fitted via 5-fold CV in `benchmark/calibrate_confidence.py`, reducing 8 kHz telephony ECE from `0.0636 -> 0.0414` and clean ECE to `0.0136`), falling back to `"unknown"` below `0.60` (empirically `41.7%` acc in `[0.5, 0.6]`). `age_bracket` and `language` remain `"unknown"`.
   - **Runtime & Offline Packaging:** Runs under `torch.inference_mode()` with pure-PyTorch log-mel filterbanks (no `torchaudio`), embedded into the Docker image at build time (`scripts/prefetch_models.py`, `HF_HUB_OFFLINE=1`), and achieves **~35.5 ms** (WAV/MP3) and **~71.8 ms** (WebM/Opus) end-to-end p50 on 5s clips (`benchmark/benchmark_e2e.py`).

4. **Web UI — Voice Rings (`app/static/index.html`, served at `GET /`)**
   - Single-file, zero-dependency scientific instrument UI: each analysed 5-second chunk adds a concentric SVG ring outward from the record/stop core, modulated live by `AnalyserNode` mic amplitude while recording.
   - **Visual encoding:** `female` = amber, `male` = teal, `unknown` = neutral grey; opacity & stroke width scale with confidence; ring texture encodes `audio_quality` (`good` = solid, `degraded` = dotted grain, `insufficient` = broken dashes), always paired with text labels.
   - **Controls & Transport:** Supports button or drag-and-drop file upload, interactive chunk timeline chips, per-call and running average latency, and a confidence-weighted browser call verdict in the core after stopping. Built around a transport-agnostic interface (`HttpTransport` over `POST /analyze` + documented `WebSocketTransport` stub) and a swappable `AudioCapture` module.

5. **Privacy Guarantee**
   - Uploaded audio bytes are processed strictly in memory (`BytesIO` and `ffmpeg` stdin/stdout pipes), never written to disk, and never logged (only non-PII telemetry such as `contact_id`, `processing_ms`, `audio_quality`, and prediction labels are logged).

## Running & Testing

```bash
# Local (with uv — recommended)
uv sync
uv run uvicorn app.main:app --reload  # UI at http://localhost:8000
uv run pytest -v                      # 11 unit & integration tests

# Docker (uv-locked CPU PyTorch + weights pre-embedded at build time, runs offline)
docker compose up --build
```


