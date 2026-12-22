"""Benchmark 3 gender classification candidates on LibriSpeech + FLEURS (5 langs).

Candidates:
  1. ECAPA-TDNN FP32 PyTorch   (JaesungHuh/voice-gender-classifier)
  2. ECAPA-TDNN INT8 ONNX      (Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2)
  3. Wav2Vec2-Base INT8 ONNX   (prithivMLmods/Common-Voice-Gender-Detection-ONNX)

Run with:
    .venv/bin/python benchmark/benchmark_gender_models.py
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import tarfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download
from safetensors.torch import load_file as load_safetensors
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio import load_audio

SEED = 42
TARGET_SR = 16000
FLEURS_LANGS = ("en_us", "fr_fr", "hi_in", "ta_in", "ur_pk")


# ---------------------------------------------------------------------------
# Model 1: ECAPA-TDNN FP32 (JaesungHuh/voice-gender-classifier)
# ---------------------------------------------------------------------------
class _SEModule(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x)


class _Bottle2neck(nn.Module):
    def __init__(
        self,
        inplanes: int,
        planes: int,
        kernel_size: Optional[int] = None,
        dilation: Optional[int] = None,
        scale: int = 8,
    ) -> None:
        super().__init__()
        width = int(math.floor(planes / scale))
        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        convs, bns = [], []
        num_pad = math.floor(kernel_size / 2) * dilation
        for _ in range(self.nums):
            convs.append(
                nn.Conv1d(
                    width,
                    width,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=num_pad,
                )
            )
            bns.append(nn.BatchNorm1d(width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.width = width
        self.se = _SEModule(planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.bn1(self.relu(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.bns[i](self.relu(self.convs[i](sp)))
            out = sp if i == 0 else torch.cat((out, sp), 1)
        out = torch.cat((out, spx[self.nums]), 1)
        out = self.se(self.bn3(self.relu(self.conv3(out))))
        return out + residual


class ECAPA_gender(nn.Module, PyTorchModelHubMixin):
    def __init__(self, C: int = 1024):
        super().__init__()
        self.C = C
        self.conv1 = nn.Conv1d(80, C, kernel_size=5, stride=1, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(C)
        self.layer1 = _Bottle2neck(C, C, kernel_size=3, dilation=2, scale=8)
        self.layer2 = _Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8)
        self.layer3 = _Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
        self.layer4 = nn.Conv1d(3 * C, 1536, kernel_size=1)
        self.attention = nn.Sequential(
            nn.Conv1d(4608, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(),
            nn.Conv1d(256, 1536, kernel_size=1),
            nn.Softmax(dim=2),
        )
        self.bn5 = nn.BatchNorm1d(3072)
        self.fc6 = nn.Linear(3072, 192)
        self.bn6 = nn.BatchNorm1d(192)
        self.fc7 = nn.Linear(192, 2)
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=512,
            win_length=400,
            hop_length=160,
            f_min=20,
            f_max=7600,
            window_fn=torch.hamming_window,
            n_mels=80,
        )
        self.register_buffer(
            "preemph_filter",
            torch.tensor([-0.97, 1.0], dtype=torch.float32).view(1, 1, 2),
            persistent=False,
        )

    def logtorchfbank(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = F.pad(x, (1, 0), "reflect")
        x = F.conv1d(x, self.preemph_filter).squeeze(1)
        x = self.mel_spec(x) + 1e-6
        x = x.log()
        return x - torch.mean(x, dim=-1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.logtorchfbank(x)
        x = self.bn1(self.relu(self.conv1(x)))
        x1 = self.layer1(x)
        x2 = self.layer2(x + x1)
        x3 = self.layer3(x + x1 + x2)
        x = self.relu(self.layer4(torch.cat((x1, x2, x3), dim=1)))
        t = x.size(-1)
        global_x = torch.cat(
            (
                x,
                torch.mean(x, dim=2, keepdim=True).repeat(1, 1, t),
                torch.sqrt(torch.var(x, dim=2, keepdim=True).clamp(min=1e-4)).repeat(
                    1, 1, t
                ),
            ),
            dim=1,
        )
        w = self.attention(global_x)
        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum((x**2) * w, dim=2) - mu**2).clamp(min=1e-4))
        x = self.bn5(torch.cat((mu, sg), 1))
        x = self.relu(self.bn6(self.fc6(x)))
        return self.fc7(x)


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / np.sum(e)


# ---------------------------------------------------------------------------
# Dataset Loader (LibriSpeech dev-clean + FLEURS 5 languages)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SampleClip:
    source: str  # "librispeech" or FLEURS lang code
    clip_id: str
    gender: str  # "male" | "female"
    wave: np.ndarray  # float32 16kHz mono


def load_benchmark_samples(
    n_libri_per_gender: int = 125,
    n_fleurs_per_lang_gender: int = 25,
) -> list[SampleClip]:
    rng = random.Random(SEED)
    samples: list[SampleClip] = []

    # 1. LibriSpeech dev-clean
    speakers_file = ROOT / "samples/LibriSpeech/SPEAKERS.TXT"
    dev_clean = ROOT / "samples/LibriSpeech/dev-clean"
    reader_gender: dict[str, str] = {}
    for line in speakers_file.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "dev-clean":
            reader_gender[parts[0]] = "male" if parts[1] == "M" else "female"

    by_gender: dict[str, list[Path]] = {"male": [], "female": []}
    for reader_dir in sorted(dev_clean.iterdir()):
        if reader_dir.is_dir() and reader_dir.name in reader_gender:
            g = reader_gender[reader_dir.name]
            flacs = sorted(reader_dir.glob("*/*.flac"))
            # Pick up to 10 clips per speaker for speaker diversity
            rng.shuffle(flacs)
            by_gender[g].extend(flacs[:10])

    for g in ("male", "female"):
        rng.shuffle(by_gender[g])
        for p in by_gender[g][:n_libri_per_gender]:
            w, _ = load_audio(p.read_bytes(), target_sr=TARGET_SR)
            samples.append(SampleClip(source="librispeech", clip_id=p.stem, gender=g, wave=w))
    print(f"  loaded {len(samples)} LibriSpeech clips", flush=True)

    # 2. FLEURS 5 languages
    fleurs_cache = ROOT / "samples/.cache/fleurs"
    for lang in FLEURS_LANGS:
        tsv = fleurs_cache / "metadata" / lang / "train.tsv"
        wanted: dict[str, list[str]] = {"male": [], "female": []}
        for line in tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 7:
                g_raw = parts[6].strip().upper()
                if g_raw in ("MALE", "FEMALE"):
                    wanted[g_raw.lower()].append(parts[1].strip())

        pick: dict[str, str] = {}
        for g in ("male", "female"):
            rng.shuffle(wanted[g])
            for fname in wanted[g][:n_fleurs_per_lang_gender]:
                pick[fname] = g

        tars = list(fleurs_cache.glob(f"*_{lang}_train.tar.gz"))
        if not tars:
            raise FileNotFoundError(f"Missing tar.gz for {lang} in {fleurs_cache}")

        lang_count = 0
        with tarfile.open(tars[0], "r:gz") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                if fname in pick:
                    fobj = tar.extractfile(member)
                    if fobj is not None:
                        w, _ = load_audio(fobj.read(), target_sr=TARGET_SR)
                        samples.append(
                            SampleClip(
                                source=lang,
                                clip_id=fname,
                                gender=pick[fname],
                                wave=w,
                            )
                        )
                        lang_count += 1
                        if lang_count >= len(pick):
                            break
        print(f"  loaded {lang_count} FLEURS {lang} clips", flush=True)

    return samples


# ---------------------------------------------------------------------------
# Metrics: Accuracy, F1, ECE, Brier
# ---------------------------------------------------------------------------
def compute_ece(probs_true_pred: list[tuple[float, bool]], n_bins: int = 10) -> float:
    total = len(probs_true_pred)
    if total == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        bucket = [
            (p, c)
            for p, c in probs_true_pred
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if not bucket:
            continue
        acc = sum(1 for _, c in bucket if c) / len(bucket)
        conf = sum(p for p, _ in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(acc - conf)
    return ece


def add_noise_8db(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wave**2))) + 1e-9
    noise_rms = rms / (10.0 ** (8.0 / 20.0))
    return (wave + rng.normal(0.0, noise_rms, size=wave.size)).astype(np.float32)


def simulate_8khz(wave: np.ndarray) -> np.ndarray:
    down = signal.resample_poly(wave, 1, 2)
    up = signal.resample_poly(down, 2, 1)[: wave.size]
    return up.astype(np.float32)


def evaluate_model(
    name: str,
    predict_fn: Callable[[np.ndarray], tuple[str, float]],
    samples: list[SampleClip],
    robust_subset: list[SampleClip],
    clips_5s: list[np.ndarray],
) -> None:
    print(f"\n==================== {name} ====================", flush=True)
    per_source: dict[str, list[bool]] = defaultdict(list)
    calib_items: list[tuple[float, bool]] = []
    brier_sum = 0.0
    tp_m = fp_m = fn_m = 0
    tp_f = fp_f = fn_f = 0
    conf_correct, conf_wrong = [], []

    for s in samples:
        pred, conf = predict_fn(s.wave)
        ok = pred == s.gender
        per_source[s.source].append(ok)
        calib_items.append((conf, ok))
        brier_sum += (conf - (1.0 if ok else 0.0)) ** 2
        if ok:
            conf_correct.append(conf)
        else:
            conf_wrong.append(conf)
        if s.gender == "male":
            if pred == "male":
                tp_m += 1
            else:
                fn_m += 1
                fp_f += 1
        else:
            if pred == "female":
                tp_f += 1
            else:
                fn_f += 1
                fp_m += 1

    overall_acc = sum(1 for _, ok in calib_items if ok) / len(calib_items)
    f1_m = (2 * tp_m) / max(2 * tp_m + fp_m + fn_m, 1)
    f1_f = (2 * tp_f) / max(2 * tp_f + fp_f + fn_f, 1)
    ece = compute_ece(calib_items)
    brier = brier_sum / len(calib_items)

    print(
        f"Overall Acc: {overall_acc * 100:.2f}% ({sum(1 for _, o in calib_items if o)}/{len(calib_items)}) | "
        f"F1(M/F): {f1_m:.3f}/{f1_f:.3f}"
    )
    print(
        f"Calibration: ECE={ece:.4f} | Brier={brier:.4f} | "
        f"MeanConf(ok)={np.mean(conf_correct):.3f} | "
        f"MeanConf(err)={np.mean(conf_wrong) if conf_wrong else 0.0:.3f}"
    )
    src_line = " | ".join(
        f"{src}: {100 * sum(vals) / len(vals):.1f}% ({sum(vals)}/{len(vals)})"
        for src, vals in per_source.items()
    )
    print(f"By Dataset:  {src_line}")

    # Noise & 8kHz robustness
    rng = np.random.default_rng(SEED)
    noisy_ok = sum(1 for s in robust_subset if predict_fn(add_noise_8db(s.wave, rng))[0] == s.gender)
    tel_ok = sum(1 for s in robust_subset if predict_fn(simulate_8khz(s.wave))[0] == s.gender)
    print(
        f"Robustness:  Noisy(8dB)={100 * noisy_ok / len(robust_subset):.1f}% ({noisy_ok}/{len(robust_subset)}) | "
        f"Telephony(8kHz)={100 * tel_ok / len(robust_subset):.1f}% ({tel_ok}/{len(robust_subset)})"
    )

    # 5s Latency benchmark
    predict_fn(clips_5s[0])  # warmup
    lat_ms = []
    for w5 in clips_5s:
        t0 = time.perf_counter()
        predict_fn(w5)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    print(
        f"5s Latency:  p50={np.percentile(lat_ms, 50):.2f}ms | "
        f"p95={np.percentile(lat_ms, 95):.2f}ms | max={max(lat_ms):.2f}ms",
        flush=True,
    )


def _to_max_seconds(wave: np.ndarray, max_seconds: float, sr: int = TARGET_SR) -> np.ndarray:
    max_n = int(max_seconds * sr)
    if wave.size <= max_n:
        return wave
    start = (wave.size - max_n) // 2
    return wave[start : start + max_n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 3 gender models on LibriSpeech + FLEURS.")
    parser.add_argument("--libri-per-gender", type=int, default=125)
    parser.add_argument("--fleurs-per-lang-gender", type=int, default=25)
    parser.add_argument("--max-seconds", type=float, default=5.0)
    args = parser.parse_args()

    torch.set_num_threads(1)

    print("Loading LibriSpeech + FLEURS (5 languages) benchmark set...", flush=True)
    t_data = time.perf_counter()
    raw_samples = load_benchmark_samples(
        n_libri_per_gender=args.libri_per_gender,
        n_fleurs_per_lang_gender=args.fleurs_per_lang_gender,
    )
    samples = [
        SampleClip(
            source=s.source,
            clip_id=s.clip_id,
            gender=s.gender,
            wave=_to_max_seconds(s.wave, args.max_seconds),
        )
        for s in raw_samples
    ]
    print(f"Loaded {len(samples)} clips (capped to <={args.max_seconds:.1f}s) in {time.perf_counter() - t_data:.2f}s", flush=True)

    # 100-clip robustness subset (50 LibriSpeech + 50 FLEURS across all 5 langs)
    libri_sub = [s for s in samples if s.source == "librispeech"][:50]
    fleurs_sub = []
    for lang in FLEURS_LANGS:
        fleurs_sub.extend([s for s in samples if s.source == lang][:10])
    robust_subset = libri_sub + fleurs_sub

    # 20 exact 5-second clips for latency benchmarking
    clips_5s = []
    target_n = 5 * TARGET_SR
    for s in samples[:20]:
        w = s.wave
        if w.size < target_n:
            w = np.tile(w, int(np.ceil(target_n / w.size)))
        clips_5s.append(w[:target_n].astype(np.float32))

    # --- Candidate 1: ECAPA-TDNN FP32 ---
    t0 = time.perf_counter()
    ecapa_fp32_path = hf_hub_download("JaesungHuh/voice-gender-classifier", "model.safetensors")
    ecapa_fp32 = ECAPA_gender(C=1024)
    state_dict = load_safetensors(ecapa_fp32_path)
    ecapa_fp32.load_state_dict(state_dict, strict=False)
    ecapa_fp32.eval()
    print(
        f"\nLoaded ECAPA-TDNN FP32 ({Path(ecapa_fp32_path).stat().st_size / 1e6:.2f} MB) "
        f"in {(time.perf_counter() - t0) * 1000:.0f}ms"
    )

    def pred_ecapa_fp32(w: np.ndarray) -> tuple[str, float]:
        with torch.inference_mode():
            logits = ecapa_fp32(torch.from_numpy(w).unsqueeze(0)).squeeze(0).numpy()
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        return ("male" if idx == 0 else "female"), float(probs[idx])

    # --- Candidate 2: ECAPA-TDNN INT8 ONNX ---
    t0 = time.perf_counter()
    ecapa_int8_path = hf_hub_download(
        "Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2",
        "onnx/model_quantized.onnx",
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    ecapa_int8_sess = ort.InferenceSession(
        ecapa_int8_path, sess_options=so, providers=["CPUExecutionProvider"]
    )
    ecapa_int8_in = ecapa_int8_sess.get_inputs()[0].name
    print(
        f"Loaded ECAPA-TDNN INT8 ONNX ({Path(ecapa_int8_path).stat().st_size / 1e6:.2f} MB) "
        f"in {(time.perf_counter() - t0) * 1000:.0f}ms"
    )

    def pred_ecapa_int8(w: np.ndarray) -> tuple[str, float]:
        logits = ecapa_int8_sess.run(None, {ecapa_int8_in: w[None, :]})[0][0]
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        return ("male" if idx == 0 else "female"), float(probs[idx])

    # --- Candidate 3: Wav2Vec2-Base INT8 ONNX ---
    t0 = time.perf_counter()
    w2v_int8_path = hf_hub_download(
        "prithivMLmods/Common-Voice-Gender-Detection-ONNX",
        "onnx/model_int8.onnx",
    )
    w2v_sess = ort.InferenceSession(
        w2v_int8_path, sess_options=so, providers=["CPUExecutionProvider"]
    )
    w2v_in = w2v_sess.get_inputs()[0].name
    print(
        f"Loaded Wav2Vec2-Base INT8 ONNX ({Path(w2v_int8_path).stat().st_size / 1e6:.2f} MB) "
        f"in {(time.perf_counter() - t0) * 1000:.0f}ms"
    )

    def pred_w2v_int8(w: np.ndarray) -> tuple[str, float]:
        # preprocessor_config.json has do_normalize=true
        norm_w = (w - float(np.mean(w))) / math.sqrt(float(np.var(w)) + 1e-7)
        logits = w2v_sess.run(None, {w2v_in: norm_w[None, :]})[0][0]
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        # Note: config.json id2label is {0: "female", 1: "male"}
        return ("female" if idx == 0 else "male"), float(probs[idx])

    evaluate_model("1. ECAPA-TDNN FP32 (PyTorch)", pred_ecapa_fp32, samples, robust_subset, clips_5s)
    evaluate_model("2. ECAPA-TDNN INT8 (ONNX)", pred_ecapa_int8, samples, robust_subset, clips_5s)
    evaluate_model("3. Wav2Vec2-Base INT8 (ONNX)", pred_w2v_int8, samples, robust_subset, clips_5s)


if __name__ == "__main__":
    main()
