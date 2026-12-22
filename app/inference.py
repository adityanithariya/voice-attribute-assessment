"""Gender attribute inference using ECAPA-TDNN FP32 (JaesungHuh/voice-gender-classifier).

The model weights (~61.9 MB MIT-licensed, trained on VoxCeleb2) are embedded into
the Docker image at build time (scripts/prefetch_models.py -> HF_HOME) and loaded
offline-first in Predictor.__init__(). Log-mel filterbanks are computed in pure
PyTorch (matching torchaudio's HTK MelSpectrogram within float32 epsilon) to
avoid extra torchaudio runtime dependencies.
"""
from __future__ import annotations

import logging
import math
import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors

from app.audio import TARGET_SR, _resample
from app.models import Attribute

logger = logging.getLogger(__name__)

DEFAULT_MODEL_REPO = "JaesungHuh/voice-gender-classifier"
DEFAULT_WEIGHTS_FILE = "model.safetensors"
# Empirically calibrated via 5-fold CV on 500 5s clips (benchmark/calibrate_confidence.py):
# improves degraded NLL/ECE (8kHz ECE 0.0636 -> 0.0414, 8dB noisy ECE 0.0381 -> 0.0337).
CALIBRATION_TEMPERATURE = 1.1120
UNKNOWN_CONFIDENCE_THRESHOLD = 0.60
MAX_INFERENCE_SECONDS = 20.0
ID2LABEL = {0: "male", 1: "female"}


def _hz_to_mel_htk(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz_htk(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _create_htk_fbanks(
    n_freqs: int = 257,
    f_min: float = 20.0,
    f_max: float = 7600.0,
    n_mels: int = 80,
    sample_rate: int = TARGET_SR,
) -> torch.Tensor:
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_pts = torch.linspace(
        _hz_to_mel_htk(torch.tensor(f_min)),
        _hz_to_mel_htk(torch.tensor(f_max)),
        n_mels + 2,
    )
    f_pts = _mel_to_hz_htk(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.min(down_slopes, up_slopes), min=0.0)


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


class ECAPAGenderNet(nn.Module):
    """ECAPA-TDNN (C=1024) binary voice gender classifier."""

    def __init__(self, C: int = 1024) -> None:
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

        self.register_buffer(
            "preemph_filter",
            torch.tensor([-0.97, 1.0], dtype=torch.float32).view(1, 1, 2),
            persistent=False,
        )
        self.register_buffer(
            "hamming_win",
            torch.hamming_window(400),
            persistent=False,
        )
        self.register_buffer(
            "mel_fb",
            _create_htk_fbanks(
                n_freqs=257,
                f_min=20.0,
                f_max=7600.0,
                n_mels=80,
                sample_rate=TARGET_SR,
            ),
            persistent=False,
        )

    def logtorchfbank(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x.unsqueeze(1), (1, 0), "reflect")
        x = F.conv1d(x, self.preemph_filter).squeeze(1)
        spec = torch.stft(
            x,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.hamming_win,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        mel = torch.matmul(spec.abs().pow(2.0).transpose(1, 2), self.mel_fb).transpose(
            1, 2
        )
        log_mel = (mel + 1e-6).log()
        return log_mel - torch.mean(log_mel, dim=-1, keepdim=True)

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


def _resolve_weights_path(repo_id: str, filename: str) -> str:
    """Load model weights strictly offline from local cache first; download only if absent."""
    cache_dir = os.environ.get("HF_HOME")
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    except Exception:
        if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}:
            raise
        logger.info("Local weights not cached; fetching %s/%s", repo_id, filename)
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=cache_dir,
            local_files_only=False,
        )


class Predictor:
    """Load ECAPA-TDNN FP32 gender model once and reuse across requests."""

    def __init__(
        self,
        repo_id: str = DEFAULT_MODEL_REPO,
        filename: str = DEFAULT_WEIGHTS_FILE,
        temperature: float = CALIBRATION_TEMPERATURE,
        unknown_threshold: float = UNKNOWN_CONFIDENCE_THRESHOLD,
    ) -> None:
        t0 = time.perf_counter()
        torch.set_num_threads(1)
        self.temperature = temperature
        self.unknown_threshold = unknown_threshold

        weights_path = _resolve_weights_path(repo_id, filename)
        state_dict = load_safetensors(weights_path)

        model = ECAPAGenderNet(C=1024)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            raise RuntimeError(f"Missing model parameters: {missing}")
        non_mel_unexpected = [k for k in unexpected if not k.startswith("mel_spec.")]
        if non_mel_unexpected:
            raise RuntimeError(f"Unexpected model parameters: {non_mel_unexpected}")

        model.eval()
        self.model = model

        # Warmup forward pass so the first HTTP request pays zero JIT/conv init cost.
        with torch.inference_mode():
            _ = self.model(torch.zeros((1, TARGET_SR), dtype=torch.float32))

        logger.info(
            "Loaded %s (%s, T=%.4f) in %.0f ms",
            repo_id,
            filename,
            self.temperature,
            (time.perf_counter() - t0) * 1000.0,
        )

    def predict(self, wave: np.ndarray, sr: int) -> dict[str, Attribute]:
        """Return 'gender' prediction + calibrated confidence; age_bracket & language stay 'unknown'."""
        if wave.size == 0 or sr <= 0:
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(),
            }

        wave_f32 = np.asarray(wave, dtype=np.float32)
        if sr != TARGET_SR:
            wave_f32 = _resample(wave_f32, sr, TARGET_SR)

        max_samples = int(MAX_INFERENCE_SECONDS * TARGET_SR)
        if wave_f32.size > max_samples:
            start = (wave_f32.size - max_samples) // 2
            wave_f32 = wave_f32[start : start + max_samples]

        tensor = torch.from_numpy(wave_f32).unsqueeze(0)
        with torch.inference_mode():
            logits = self.model(tensor).squeeze(0)
            probs = F.softmax(logits / self.temperature, dim=-1).numpy()

        idx = int(np.argmax(probs))
        conf = round(float(probs[idx]), 4)
        label = ID2LABEL[idx] if conf >= self.unknown_threshold else "unknown"

        return {
            "gender": Attribute(prediction=label, confidence=conf),
            "age_bracket": Attribute(),
            "language": Attribute(),
        }
