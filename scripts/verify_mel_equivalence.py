"""Verify pure-PyTorch HTK MelSpectrogram matches torchaudio.transforms.MelSpectrogram.

Run with:
    .venv/bin/python scripts/verify_mel_equivalence.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _hz_to_mel_htk(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz_htk(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_htk_fbanks(
    n_freqs: int = 257,
    f_min: float = 20.0,
    f_max: float = 7600.0,
    n_mels: int = 80,
    sample_rate: int = 16000,
) -> torch.Tensor:
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_min = _hz_to_mel_htk(torch.tensor(f_min))
    m_max = _hz_to_mel_htk(torch.tensor(f_max))
    m_pts = torch.linspace(m_min, m_max, n_mels + 2)
    f_pts = _mel_to_hz_htk(m_pts)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = torch.clamp(torch.min(down_slopes, up_slopes), min=0.0)
    return fb  # shape (n_freqs, n_mels)


def pure_logtorchfbank(x: torch.Tensor, fb: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    preemph = torch.tensor([-0.97, 1.0], dtype=torch.float32).view(1, 1, 2)
    x = F.conv1d(F.pad(x.unsqueeze(1), (1, 0), "reflect"), preemph).squeeze(1)
    spec = torch.stft(
        x,
        n_fft=512,
        hop_length=160,
        win_length=400,
        window=win,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    power = spec.abs().pow(2.0)  # (B, 257, T)
    mel = torch.matmul(power.transpose(1, 2), fb).transpose(1, 2)  # (B, 80, T)
    log_mel = (mel + 1e-6).log()
    return log_mel - torch.mean(log_mel, dim=-1, keepdim=True)


def main() -> None:
    wave, sr = sf.read(ROOT / "tests/fixtures/speech_sample.flac", dtype="float32")
    x = torch.from_numpy(wave).unsqueeze(0)

    ta_mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,
        win_length=400,
        hop_length=160,
        f_min=20,
        f_max=7600,
        window_fn=torch.hamming_window,
        n_mels=80,
    )
    preemph = torch.tensor([-0.97, 1.0], dtype=torch.float32).view(1, 1, 2)
    x_pe = F.conv1d(F.pad(x.unsqueeze(1), (1, 0), "reflect"), preemph).squeeze(1)
    ref = (ta_mel(x_pe) + 1e-6).log()
    ref = ref - torch.mean(ref, dim=-1, keepdim=True)

    fb = create_htk_fbanks()
    win = torch.hamming_window(400)
    cand = pure_logtorchfbank(x, fb, win)

    max_diff = float(torch.max(torch.abs(ref - cand)))
    mean_diff = float(torch.mean(torch.abs(ref - cand)))
    print(f"Pure PyTorch vs torchaudio logtorchfbank: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")


if __name__ == "__main__":
    main()
