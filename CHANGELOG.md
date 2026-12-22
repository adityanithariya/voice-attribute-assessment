# Engineering Changelog & Benchmark Log

Chronological record of architectural decisions, trade-offs, and reproducible benchmark results across each step of the Caller Attribute Inference service.

---

## Step 4 — Containerization, `uv` Migration & Live Verification

- **Dependency Management (`pyproject.toml`, `uv.lock`, `requirements.txt`):** Migrated Docker builds to `uv sync --locked --no-dev` using `pyproject.toml` + `uv.lock` with `[tool.uv.sources]` routing Linux `torch==2.16.0` to `https://download.pytorch.org/whl/cpu` (avoiding multi-GB CUDA wheels), while keeping `requirements.txt` updated (`torch>=2.5`).
- **Lean Build Context (`.dockerignore`, `Dockerfile`):** Added `.dockerignore` excluding `.git`, `.venv`, `samples/`, `benchmark/`, `*.whl`, and `*.png`; installed `ffmpeg` + `libsndfile1` in `python:3.12-slim`; fixed multi-line `ENV`/`RUN` continuations and cached `uv` downloads via BuildKit cache mount; pre-embedded `JaesungHuh/voice-gender-classifier` (`61.91 MB`) and Silero VAD ONNX weights during build with `HF_HUB_OFFLINE=1`.
- **Live Container Smoke Test (`docker compose up`):**
  - Offline model load: `136 ms` (`HF_HUB_OFFLINE=1`)
  - `GET /healthz` -> `200 {"ok":true}`
  - `GET /` -> `200 text/html` (`50,224 B` Voice Rings UI)
  - `POST /analyze` (`tests/fixtures/speech_sample.flac`) -> `male` (`0.9853`), `good`, `106 ms`
  - `POST /analyze` (`tests/fixtures/speech_female.flac`) -> `female` (`0.991`), `good`, `87 ms`
  - `POST /analyze` (corrupt bytes) -> `200`, `unknown` (`0.0`), `insufficient`, `87 ms`

---

## Step 3 — Voice Rings Web UI (`app/static/index.html`, `GET /`)

- **Concept & Layout:** Redesigned `app/static/index.html` as a calm, dark-ink scientific instrument (`Voice Rings`) served at `GET /`. Each analysed 5-second chunk adds an outward concentric SVG ring from the central record/stop core; while recording, an outermost live ring modulates with `Web Audio AnalyserNode` mic RMS amplitude before locking in.
- **Visual Encoding & Summary:** Hue encodes prediction (`female` = amber, `male` = teal, `unknown` = grey), opacity & stroke width encode confidence, and ring texture encodes `audio_quality` (`good` = smooth solid, `degraded` = dotted grain, `insufficient` = broken dashes) alongside explicit text labels. Stopping computes a confidence-weighted call verdict in the browser inside the core.
- **Timeline & Upload:** Bottom timeline strip renders per-chunk chips (`#1`, `#2`, ...); hovering/tapping highlights the matching ring and inspects its full `/analyze` response. Supports both upload button and drag-and-drop onto the ring stage.
- **Transport-Agnostic Architecture:** Isolated `fetch` inside `HttpTransport` (`start`, `sendChunk`, `stop`, `close`, `onResult`/`onError`/`onStatus` across `idle|connecting|open|reconnecting|closed`) emitting `{ seq, isFinal, latencyMs, data }`, with a documented `WebSocketTransport` stub selectable in one config line (`ACTIVE_TRANSPORT`) and a decoupled `AudioCapture` module (`5000 ms` self-contained `MediaRecorder` slices, tracks stopped & buffers released immediately, zero `localStorage`/`IndexedDB`).
- **Verification:** `test_ui_index_served` and full suite (`11/11` passing).

---

## Step 2 — Gender Inference Implementation & End-to-End Benchmark (`87a57f3`)

**Selected Model:** **ECAPA-TDNN FP32 (`JaesungHuh/voice-gender-classifier`)**
- **Decision rationale:** Tied within 0.2% of ECAPA-TDNN INT8 ONNX on 5s-chunk accuracy (**95.60%** vs **95.80%** across 500 clips) and cleanly ahead of Wav2Vec2-Base (**93.60%**), while delivering the fastest, most consistent CPU latency (**22.82 ms p50 / 23.47 ms max** on 5s audio), strong calibration (**ECE = 0.0164**, **Brier = 0.0334**), and zero training overlap with LibriSpeech or FLEURS (trained on VoxCeleb2 with MUSAN/RIR augmentation).
- **Pure-PyTorch MelSpectrogram (`app/inference.py`):** Replaced `torchaudio.transforms.MelSpectrogram` with pure-PyTorch `torch.stft` + HTK filterbanks (`scripts/verify_mel_equivalence.py`: `max_diff=7.20e-05`, `mean_diff=1.26e-06`), removing `torchaudio` from runtime/Docker dependencies.
- **Inference & Offline Packaging:** Uses `torch.inference_mode()` (in both `app/audio.py` and `app/inference.py`), embeds model weights into the Docker image at build time (`scripts/prefetch_models.py` -> `HF_HOME=/app/model_cache` + `HF_HUB_OFFLINE=1`, with offline-first `_resolve_weights_path()`), warms up at startup (`~882 ms` total), caps runtime clips at `20.0s`, and falls back to `"unknown"` when calibrated confidence `< 0.60`.

### Empirical Confidence Calibration (`benchmark/calibrate_confidence.py`, 500 × `<=5s` clips)
Fitted softmax temperature $T^*$ via **5-fold cross-validation** minimizing NLL on centered `<=5.0s` chunks:
- **5-Fold Optimal Temperatures:** `[1.1321, 1.1302, 0.9680, 1.1617, 1.1680]` -> **`T* = 1.1120`** (`std = 0.0736`).
- **Clean 500 × 5s clips (`95.60%` acc):**
  - `T = 1.0000`: `NLL = 0.1372`, `Brier = 0.0334`, `ECE = 0.0164`, `MCE = 0.1657`, `MeanConf(ok/err) = 0.9712 / 0.7835`
  - `T* = 1.1120`: `NLL = 0.1357`, `Brier = 0.0335`, **`ECE = 0.0136`**, **`MCE = 0.1484`**, `MeanConf(ok/err) = 0.9640 / 0.7733` (`OOF CV NLL = 0.1408`, `OOF ECE = 0.0169`)
  - Reliability bins at `T* = 1.1120` validate the `0.60` `"unknown"` cutoff: `[0.5, 0.6]` (`n=12`) has `41.7%` empirical accuracy (near coin-flip), rising to `71.4%` in `[0.6, 0.7]`, `78.6%` in `[0.7, 0.8]`, `100.0%` in `[0.8, 0.9]`, and `97.8%` in `[0.9, 1.0]`.
- **Degraded 100 × 5s clips (where calibration matters most):**
  - **Noisy 8 dB (`95.0%` acc):** `T = 1.0` (`NLL = 0.2008`, `ECE = 0.0381`) -> `T* = 1.1120` (**`NLL = 0.1943`**, **`ECE = 0.0337`**).
  - **Telephony 8 kHz (`91.0%` acc):** `T = 1.0` (`NLL = 0.2405`, `Brier = 0.0658`, `ECE = 0.0636`) -> `T* = 1.1120` (**`NLL = 0.2306`**, **`Brier = 0.0643`**, **`ECE = 0.0414`**, a **35% ECE reduction**).

### End-to-End 5-Second Pipeline Latency (`benchmark/benchmark_e2e.py`, 15 LibriSpeech clips)
| Format (5s clip) | Decode p50 | Silero VAD p50 | ECAPA FP32 p50 | End-to-End p50 (p95 / max) |
| :--- | :---: | :---: | :---: | :---: |
| **WAV 16 kHz mono** | 0.22 ms | 12.48 ms | 22.94 ms | **35.49 ms** (50.39 / 67.08 ms) |
| **MP3** | 0.55 ms | 12.38 ms | 22.64 ms | **35.66 ms** (36.15 / 36.81 ms) |
| **WebM / Opus** | 33.06 ms | 12.72 ms | 25.64 ms | **71.83 ms** (73.41 / 73.83 ms) |

---

## Step 2 (Benchmarking) — Gender Inference Model Selection (5-Second Chunks)

**Goal:** Select a public-weight gender classification model (`male | female | unknown`) that stays well under the `<500 ms` CPU end-to-end budget on a 5-second clip, generalizes across languages and telephony/noisy conditions, and provides well-calibrated confidence scores.

### Candidates Benchmarked (`benchmark/benchmark_gender_models.py`)
1. **ECAPA-TDNN FP32 (PyTorch)** — [`JaesungHuh/voice-gender-classifier`](https://huggingface.co/JaesungHuh/voice-gender-classifier) (`61.91 MB`, MIT, trained on VoxCeleb2; `0: male, 1: female`)
2. **ECAPA-TDNN INT8 (ONNX)** — [`Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2`](https://huggingface.co/Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2) (`16.06 MB`, MIT, quantized ONNX export; `0: male, 1: female`)
3. **Wav2Vec2-Base INT8 (ONNX)** — [`prithivMLmods/Common-Voice-Gender-Detection-ONNX`](https://huggingface.co/prithivMLmods/Common-Voice-Gender-Detection-ONNX) (`95.39 MB`, Apache 2.0, trained on Common Voice; `0: female, 1: male`)

### Evaluation Dataset & Protocol
- **500 balanced clean clips** (`seed=42`, 16 kHz mono, centered **`<=5.0s` chunks**):
  - **250 LibriSpeech `dev-clean`** (`125` male, `125` female across all 40 speakers)
  - **250 FLEURS** across 5 languages (`50` clips per language — `25` male, `25` female each for `en_us`, `fr_fr`, `hi_in`, `ta_in`, `ur_pk`)
- **100-clip robustness subset** (`50` LibriSpeech + `50` FLEURS, `10` per language, `<=5.0s` chunks): additive white noise at `8 dB` SNR and `8 kHz` telephony band-limiting (`16 kHz -> 8 kHz -> 16 kHz`).
- **Latency**: single-thread CPU (`torch.set_num_threads(1)` / `intra_op_num_threads=1`) across `20` padded/sliced `5.0s` clips after warmup.

### Benchmark Results (500 Clips, `<=5.0s` Chunks)

| Metric | ECAPA-TDNN FP32 (PyTorch) | ECAPA-TDNN INT8 (ONNX) | Wav2Vec2-Base INT8 (ONNX) |
| :--- | :---: | :---: | :---: |
| **Weights Size** | 61.91 MB | **16.06 MB** | 95.39 MB |
| **Model Load Time** | 670 ms | **409 ms** | 615 ms |
| **Overall Accuracy (500 × `<=5s`)** | 95.60% (478/500) | **95.80% (479/500)** | 93.60% (468/500) |
| **F1 Score (Male / Female)** | 0.954 / 0.958 | **0.957 / 0.959** | 0.935 / 0.937 |
| **LibriSpeech (`en`, 250 clips)** | 93.6% (234/250) | **94.4% (236/250)** | 90.4% (226/250) |
| **FLEURS `en_us` (50 clips)** | **98.0% (49/50)** | **98.0% (49/50)** | 96.0% (48/50) |
| **FLEURS `fr_fr` (50 clips)** | 98.0% (49/50) | 98.0% (49/50) | **100.0% (50/50)** |
| **FLEURS `hi_in` (50 clips)** | **100.0% (50/50)** | **100.0% (50/50)** | **100.0% (50/50)** |
| **FLEURS `ta_in` (50 clips)** | **92.0% (46/50)** | 90.0% (45/50) | 88.0% (44/50) |
| **FLEURS `ur_pk` (50 clips)** | **100.0% (50/50)** | **100.0% (50/50)** | **100.0% (50/50)** |
| **Robustness: Noisy 8 dB (100 clips)** | **95.0% (95/100)** | **95.0% (95/100)** | 93.0% (93/100) |
| **Robustness: 8 kHz Telephony (100 clips)** | 91.0% (91/100) | 93.0% (93/100) | **95.0% (95/100)** |
| **Calibration: ECE (10-bin, raw T=1.0)** | 0.0164 | **0.0137** | 0.0554 |
| **Calibration: Brier Score (raw T=1.0)** | **0.0334** | 0.0350 | 0.0602 |
| **Mean Confidence (Correct / Error)** | **0.971 / 0.784** | 0.968 / 0.812 | 0.988 / 0.952 |
| **5s CPU Latency (p50 / p95 / max)** | **22.82 / 23.28 / 23.47 ms** | 47.57 / 49.21 / 68.83 ms | 176.98 / 202.12 / 228.16 ms |

### Key Observations
- **ECAPA-TDNN** outperforms Wav2Vec2-Base on 5s chunks across overall accuracy (`95.6–95.8%` vs `93.6%`), calibration (`0.0137–0.0164` ECE vs `0.0554`), error confidence separation (`0.784–0.812` vs `0.952` overconfident errors), and CPU latency (`22.8–47.6 ms` vs `177.0 ms`).
- **ECAPA-TDNN FP32 (PyTorch)** vs **ECAPA-TDNN INT8 (ONNX)**:
  - **FP32 PyTorch** is **2.1× faster with tight tail latency (`22.8 ms` p50 / `23.5 ms` max)**, lowest Brier (`0.0334`), and highest Tamil accuracy (`92%`), at `61.91 MB` weights.
  - **INT8 ONNX** is **4× smaller (`16.06 MB`)**, avoids `torchaudio` dependencies, and achieves slightly lower raw ECE (`0.0137`), at `47.6 ms` p50 (`68.8 ms` max).

---

## Step 1 — In-Memory Audio Ingestion & Quality Assessment (`6400229`)

### Architecture Decisions & Caveats
- **Hybrid In-Memory Decoding (`soundfile` + `ffmpeg` pipe fallback)**:
  - `soundfile` (`io.BytesIO` + `scipy.signal.resample_poly`) decodes WAV, FLAC, OGG, and MP3 in **~0.15–3 ms** except formats like `m4a` and browser-recorded `webm/opus`.
  - `ffmpeg` (`pipe:0` -> `pipe:1` f32le mono 16 kHz) serves as fallback so any browser/telephony codec is covered without ever writing caller audio (PII) to disk.
  - **Known caveat:** Upsampling low-sample-rate telephony audio (typically `8 kHz`) to `16 kHz` mono does not recover frequency content above the original `4 kHz` Nyquist limit; original sample rate (`orig_sr`) is tracked and logged via `AudioInfo`.
- **Voice Activity Detection (`silero-vad` ONNX vs. Custom DSP)**:
  - Initial prototype used a custom DSP VAD (25 ms/10 ms framing, 300–3400 Hz Butterworth bandpass ratio, ZCR, FFT spectral flatness, adaptive 15th/90th percentile energy threshold, and envelope CV guard).
  - Replaced custom DSP VAD with **`silero-vad` (`onnx=True` via `onnxruntime`)** to eliminate brittle hand-tuned thresholds while reliably rejecting white noise, steady 440 Hz dial tones, and non-speech hum within the latency budget.
  - **PyTorch 2.16 compatibility note:** `torch==2.16.0` removed `torch.jit.load`, which `silero-vad` (`onnx=False`) relies on; switching to `load_silero_vad(onnx=True)` uses the bundled ONNX weights via `onnxruntime` and warms up at FastAPI startup (`warmup_vad()`, `~90 ms`).
  - **Trade-offs accepted:** `silero-vad` brings `torch` into dependencies (even in ONNX mode), adds `~12 ms` per 5s clip vs `~1.8 ms` for pure DSP, supports only `8 kHz` / `16 kHz` natively, and rejects synthetic sine-wave test signals—requiring a compact CC-BY-4.0 real speech fixture (`tests/fixtures/speech_sample.flac`, `52.4 KB`) for self-contained tests.
- **Graceful Degradation & Privacy**:
  - `POST /analyze` catches `AudioDecodeError` and returns HTTP `200` with `audio_quality="insufficient"` rather than `500`, skips inference when `audio_quality == "insufficient"`, and logs only non-PII telemetry (`contact_id`, decoder, duration, SNR, quality, latency).

### Ingestion Latency Benchmarks (5-second clips, 10 LibriSpeech samples)

#### 1a. Baseline (Custom DSP VAD — `benchmark_audio.py` initial run)
| Format (5s clip) | Decoder | Decode p50 (max) | Quality p50 | Total Ingestion p50 |
| :--- | :--- | :---: | :---: | :---: |
| **WAV 16 kHz mono** | `soundfile` | 0.14 ms (0.16 ms) | 1.84 ms | **1.98 ms** |
| **MP3** | `soundfile` | 0.46 ms (0.68 ms) | 1.90 ms | **2.35 ms** |
| **FLAC 16 kHz mono** | `soundfile` | 0.58 ms (0.77 ms) | 1.85 ms | **2.47 ms** |
| **WAV 48 kHz stereo** *(downmix + resample)* | `soundfile` | 2.80 ms (3.04 ms) | 1.88 ms | **4.69 ms** |
| **WebM / Opus** *(browser recording)* | `ffmpeg` pipe | 27.61 ms (28.19 ms) | 2.58 ms | **30.19 ms** |

#### 1b. Final Step 1 (Silero VAD ONNX — `benchmark/benchmark_audio.py`)
| Format (5s clip) | Decoder | Decode p50 (max) | Quality + Silero VAD p50 (max) | Total Ingestion p50 |
| :--- | :--- | :---: | :---: | :---: |
| **WAV 16 kHz mono** | `soundfile` | 0.16 ms (0.21 ms) | 12.23 ms (12.68 ms) | **12.41 ms** |
| **MP3** | `soundfile` | 0.48 ms (0.60 ms) | 12.27 ms (12.35 ms) | **12.75 ms** |
| **FLAC 16 kHz mono** | `soundfile` | 0.61 ms (0.74 ms) | 12.22 ms (12.47 ms) | **12.84 ms** |
| **WAV 48 kHz stereo** *(downmix + resample)* | `soundfile` | 2.89 ms (3.01 ms) | 12.36 ms (12.71 ms) | **15.25 ms** |
| **WebM / Opus** *(browser recording)* | `ffmpeg` pipe | 31.68 ms (51.04 ms) | 12.85 ms (13.07 ms) | **44.50 ms** |

#### 1c. Quality Classification Checks (`benchmark/benchmark_audio.py`)
| Test Case | Quality | Reason | Active Speech | Measured SNR |
| :--- | :---: | :--- | :---: | :---: |
| Clean speech (5s) | `good` | `ok` | 4.49 s | 40.9 dB |
| Speech + noise (15 dB) | `good` | `ok` | 4.49 s | 13.7 dB |
| Speech + noise (8 dB) | `degraded` | `noisy` | 4.45 s | 6.6 dB |
| Short active window (0.7s) | `degraded` | `short_speech` | 0.70 s | 25.0 dB |
| Speech + noise (2 dB) | `insufficient` | `extreme_noise` | 4.45 s | 0.9 dB |
| Speech + noise (-5 dB) | `insufficient` | `extreme_noise` | 3.19 s | -7.0 dB |
| Too short (0.3s) | `insufficient` | `too_short` | 0.00 s | 0.0 dB |
| Pure white noise (3s) | `insufficient` | `no_speech_detected` | 0.00 s | 0.0 dB |
| Pure 440 Hz tone (3s) | `insufficient` | `no_speech_detected` | 0.00 s | 0.0 dB |
| Heavy clipping (23.4% clipped) | `insufficient` | `heavy_clipping` | 0.00 s | 0.0 dB |
| Digital silence (3s) | `insufficient` | `silence` | 0.00 s | 0.0 dB |

- **Tests (`tests/test_analyze.py`)**: 7/7 passing (`test_healthz`, `test_load_audio_soundfile_resamples_and_downmixes`, `test_load_audio_compressed_formats[mp3|webm]`, `test_load_audio_rejects_empty_and_corrupt`, `test_quality_assessment_classifications`, `test_analyze_returns_contract_on_good_and_bad_uploads`).
