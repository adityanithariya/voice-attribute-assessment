# Engineering Changelog & Benchmark Log

Chronological record of architectural decisions, trade-offs, and reproducible benchmark results across each step of the Caller Attribute Inference service.

---

## Step 2 — Gender Inference Model Selection *(Benchmarking Complete)*

**Goal:** Select a public-weight gender classification model (`male | female | unknown`) that stays well under the `<500 ms` CPU end-to-end budget on a 5-second clip, generalizes across languages and telephony/noisy conditions, and provides well-calibrated confidence scores.

### Candidates Benchmarked (`benchmark/benchmark_gender_models.py`)
1. **ECAPA-TDNN FP32 (PyTorch)** — [`JaesungHuh/voice-gender-classifier`](https://huggingface.co/JaesungHuh/voice-gender-classifier) (`61.91 MB`, MIT, trained on VoxCeleb2; `0: male, 1: female`)
2. **ECAPA-TDNN INT8 (ONNX)** — [`Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2`](https://huggingface.co/Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2) (`16.06 MB`, MIT, quantized ONNX export; `0: male, 1: female`)
3. **Wav2Vec2-Base INT8 (ONNX)** — [`prithivMLmods/Common-Voice-Gender-Detection-ONNX`](https://huggingface.co/prithivMLmods/Common-Voice-Gender-Detection-ONNX) (`95.39 MB`, Apache 2.0, trained on Common Voice; `0: female, 1: male`)

### Evaluation Dataset & Protocol
- **500 balanced clean clips** (`seed=42`, 16 kHz mono):
  - **250 LibriSpeech `dev-clean`** (`125` male, `125` female across all 40 speakers)
  - **250 FLEURS** across 5 languages (`50` clips per language — `25` male, `25` female each for `en_us`, `fr_fr`, `hi_in`, `ta_in`, `ur_pk`)
- **100-clip robustness subset** (`50` LibriSpeech + `50` FLEURS, `10` per language): additive white noise at `8 dB` SNR and `8 kHz` telephony band-limiting (`16 kHz -> 8 kHz -> 16 kHz`).
- **Latency**: single-thread CPU (`torch.set_num_threads(1)` / `intra_op_num_threads=1`) across `20` padded/sliced `5.0s` clips after warmup.

### Benchmark Results (500 Clips)

| Metric | ECAPA-TDNN FP32 (PyTorch) | ECAPA-TDNN INT8 (ONNX) | Wav2Vec2-Base INT8 (ONNX) |
| :--- | :---: | :---: | :---: |
| **Weights Size** | 61.91 MB | **16.06 MB** | 95.39 MB |
| **Model Load Time** | 1,326 ms | **475 ms** | 1,620 ms |
| **Overall Accuracy (500 clips)** | **96.00% (480/500)** | **96.00% (480/500)** | 93.80% (469/500) |
| **F1 Score (Male / Female)** | **0.959 / 0.961** | **0.959 / 0.961** | 0.938 / 0.938 |
| **LibriSpeech (`en`, 250 clips)** | 93.6% (234/250) | **94.4% (236/250)** | 90.8% (227/250) |
| **FLEURS `en_us` (50 clips)** | **98.0% (49/50)** | **98.0% (49/50)** | 96.0% (48/50) |
| **FLEURS `fr_fr` (50 clips)** | 98.0% (49/50) | 98.0% (49/50) | **100.0% (50/50)** |
| **FLEURS `hi_in` (50 clips)** | **100.0% (50/50)** | **100.0% (50/50)** | **100.0% (50/50)** |
| **FLEURS `ta_in` (50 clips)** | **96.0% (48/50)** | 92.0% (46/50) | 88.0% (44/50) |
| **FLEURS `ur_pk` (50 clips)** | **100.0% (50/50)** | **100.0% (50/50)** | **100.0% (50/50)** |
| **Robustness: Noisy 8 dB (100 clips)** | 94.0% (94/100) | **95.0% (95/100)** | **95.0% (95/100)** |
| **Robustness: 8 kHz Telephony (100 clips)** | 93.0% (93/100) | 93.0% (93/100) | **95.0% (95/100)** |
| **Calibration: ECE (10-bin, lower better)** | 0.0208 | **0.0135** | 0.0522 |
| **Calibration: Brier Score (lower better)** | **0.0305** | 0.0326 | 0.0579 |
| **Mean Confidence (Correct / Error)** | **0.972 / 0.784** | 0.967 / 0.792 | 0.990 / 0.952 |
| **5s CPU Latency (p50 / p95 / max)** | **22.60 / 23.02 / 23.09 ms** | 52.43 / 84.57 / 94.11 ms | 186.72 / 210.72 / 211.81 ms |

### Key Observations
- **ECAPA-TDNN** outperforms Wav2Vec2-Base across the 500-clip evaluation on overall accuracy (`96.0%` vs `93.8%`), calibration (`0.0135–0.0208` ECE vs `0.0522`), error confidence separation (`0.784–0.792` vs `0.952` overconfident errors), and CPU latency (`22.6–52.4 ms` vs `186.7 ms`).
- **ECAPA-TDNN FP32 (PyTorch)** vs **ECAPA-TDNN INT8 (ONNX)**:
  - Tied at **`96.00%` (480/500)** accuracy and **`0.959/0.961`** F1.
  - **FP32 PyTorch** is **2.3× faster with tight tail latency (`22.6 ms` p50 / `23.1 ms` max)** and higher Tamil accuracy (`96%` vs `92%`), at `61.91 MB` weights.
  - **INT8 ONNX** is **4× smaller (`16.06 MB`)**, avoids `torchaudio` dependencies, and achieves the lowest `ECE` (`0.0135`) and slightly higher noisy accuracy (`95.0%`), at `52.4 ms` p50 (`94.1 ms` max).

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
