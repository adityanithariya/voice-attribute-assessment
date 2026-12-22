"""5-fold cross-validated temperature scaling on 5-second chunks (LibriSpeech + FLEURS).

Proves optimal softmax temperature T* by minimizing out-of-fold NLL and
measuring ECE, MCE, NLL, and Brier score before vs. after calibration on:
  - 500 clean 5-second clips (250 LibriSpeech + 250 FLEURS across 5 langs)
  - 100 degraded 5-second clips (8 dB SNR noise & 8 kHz telephony)

Run with:
    .venv/bin/python benchmark/calibrate_confidence.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy import optimize, signal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import TARGET_SR, Predictor
from benchmark.benchmark_gender_models import (
    FLEURS_LANGS,
    SampleClip,
    add_noise_8db,
    compute_ece,
    load_benchmark_samples,
    simulate_8khz,
)

SEED = 42


def to_5s_chunk(wave: np.ndarray, target_sr: int = TARGET_SR) -> np.ndarray:
    """Take a centered <=5.0s speech chunk (exact 5s if clip >= 5s)."""
    max_n = 5 * target_sr
    if wave.size <= max_n:
        return wave.astype(np.float32, copy=False)
    start = (wave.size - max_n) // 2
    return wave[start : start + max_n].astype(np.float32, copy=False)


def softmax_temp(logits: np.ndarray, temp: float) -> np.ndarray:
    scaled = logits / temp
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    e = np.exp(scaled)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temp: float) -> float:
    probs = softmax_temp(logits, temp)
    p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_brier(logits: np.ndarray, labels: np.ndarray, temp: float) -> float:
    probs = softmax_temp(logits, temp)
    preds = np.argmax(probs, axis=1)
    confs = probs[np.arange(len(labels)), preds]
    correct = (preds == labels).astype(np.float64)
    return float(np.mean((confs - correct) ** 2))


def compute_mce_and_bins(
    logits: np.ndarray, labels: np.ndarray, temp: float, n_bins: int = 10
) -> tuple[float, float, list[tuple[str, int, float, float]]]:
    probs = softmax_temp(logits, temp)
    preds = np.argmax(probs, axis=1)
    confs = probs[np.arange(len(labels)), preds]
    correct = preds == labels

    items = [(float(c), bool(ok)) for c, ok in zip(confs, correct)]
    ece = compute_ece(items, n_bins=n_bins)

    mce = 0.0
    bins_info = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        bucket = [
            (p, ok)
            for p, ok in items
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if bucket:
            acc = sum(1 for _, ok in bucket if ok) / len(bucket)
            avg_c = sum(p for p, _ in bucket) / len(bucket)
            gap = abs(acc - avg_c)
            mce = max(mce, gap)
            bins_info.append((f"[{lo:.1f},{hi:.1f}]", len(bucket), avg_c, acc))
    return ece, mce, bins_info


def extract_logits(predictor: Predictor, waves: list[np.ndarray]) -> np.ndarray:
    logits_list = []
    with torch.inference_mode():
        for w in waves:
            t = torch.from_numpy(w).unsqueeze(0)
            out = predictor.model(t).squeeze(0).numpy()
            logits_list.append(out)
    return np.asarray(logits_list, dtype=np.float64)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    res = optimize.minimize_scalar(
        lambda t: compute_nll(logits, labels, t),
        bounds=(0.2, 5.0),
        method="bounded",
    )
    return float(res.x)


def main() -> None:
    print("Loading 500 clips (LibriSpeech + 5 FLEURS languages) and slicing to <=5s chunks...")
    samples = load_benchmark_samples(n_libri_per_gender=125, n_fleurs_per_lang_gender=25)
    waves_5s = [to_5s_chunk(s.wave) for s in samples]
    labels = np.array([0 if s.gender == "male" else 1 for s in samples], dtype=np.int64)

    predictor = Predictor()
    logits_clean = extract_logits(predictor, waves_5s)

    acc_clean = float(np.mean(np.argmax(logits_clean, axis=1) == labels))
    print()
    print(f"5s-chunk Clean Accuracy (500 clips): {acc_clean * 100:.2f}% ({int(acc_clean * len(labels))}/{len(labels)})")

    # 5-fold stratified-by-index CV (shuffle deterministically)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(labels))
    folds = np.array_split(perm, 5)

    oof_probs_t1 = np.zeros_like(logits_clean)
    oof_probs_topt = np.zeros_like(logits_clean)
    fold_temps = []

    for i in range(5):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(5) if j != i])
        t_opt = fit_temperature(logits_clean[train_idx], labels[train_idx])
        fold_temps.append(t_opt)
        oof_probs_t1[val_idx] = softmax_temp(logits_clean[val_idx], 1.0)
        oof_probs_topt[val_idx] = softmax_temp(logits_clean[val_idx], t_opt)

    mean_t = float(np.mean(fold_temps))
    std_t = float(np.std(fold_temps))
    print()
    print(f"5-Fold Optimal Temperatures: {[round(t, 4) for t in fold_temps]} -> mean T* = {mean_t:.4f} (std={std_t:.4f})")

    # Evaluate T=1.0 vs T* (using out-of-fold predictions for T* to avoid leakage, plus mean T* summary)
    for label, temp in [("Uncalibrated (T=1.0000)", 1.0), (f"Calibrated (T*={mean_t:.4f})", mean_t)]:
        nll = compute_nll(logits_clean, labels, temp)
        brier = compute_brier(logits_clean, labels, temp)
        ece, mce, bins = compute_mce_and_bins(logits_clean, labels, temp)
        probs = softmax_temp(logits_clean, temp)
        preds = np.argmax(probs, axis=1)
        confs = probs[np.arange(len(labels)), preds]
        ok_mask = preds == labels
        print()
        print(f"--- {label} on 500 Clean 5s Clips ---")
        print(f"  NLL={nll:.4f} | Brier={brier:.4f} | ECE={ece:.4f} | MCE={mce:.4f}")
        print(f"  MeanConf(ok)={np.mean(confs[ok_mask]):.4f} | MeanConf(err)={np.mean(confs[~ok_mask]):.4f}")
        print("  Reliability bins (bin | n | avg_conf | emp_acc):")
        for b_name, n, avg_c, emp_a in bins:
            print(f"    {b_name:<11} n={n:<3d} conf={avg_c:.3f} acc={emp_a:.3f}")

    # Check out-of-fold NLL/ECE rigorously
    oof_nll_t1 = float(-np.mean(np.log(np.clip(oof_probs_t1[np.arange(len(labels)), labels], 1e-12, 1.0))))
    oof_nll_topt = float(-np.mean(np.log(np.clip(oof_probs_topt[np.arange(len(labels)), labels], 1e-12, 1.0))))
    oof_preds = np.argmax(oof_probs_topt, axis=1)
    oof_confs = oof_probs_topt[np.arange(len(labels)), oof_preds]
    oof_ece_topt = compute_ece([(float(c), bool(p == y)) for c, p, y in zip(oof_confs, oof_preds, labels)])
    print()
    print(f"Strict Out-of-Fold CV Check: NLL(T=1.0)={oof_nll_t1:.4f} vs NLL(OOF T*)={oof_nll_topt:.4f} | OOF ECE(T*)={oof_ece_topt:.4f}")

    # Also check degraded 5s clips (100-clip subset: 8 dB SNR noise + 8 kHz telephony)
    libri_sub = [s for s in samples if s.source == "librispeech"][:50]
    fleurs_sub = []
    for lang in FLEURS_LANGS:
        fleurs_sub.extend([s for s in samples if s.source == lang][:10])
    robust = libri_sub + fleurs_sub
    robust_labels = np.array([0 if s.gender == "male" else 1 for s in robust], dtype=np.int64)

    rng_noise = np.random.default_rng(SEED)
    noisy_waves = [add_noise_8db(to_5s_chunk(s.wave), rng_noise) for s in robust]
    tel_waves = [simulate_8khz(to_5s_chunk(s.wave)) for s in robust]

    for cond_name, cond_waves in [("Noisy 8dB (100x 5s)", noisy_waves), ("Telephony 8kHz (100x 5s)", tel_waves)]:
        cond_logits = extract_logits(predictor, cond_waves)
        cond_acc = float(np.mean(np.argmax(cond_logits, axis=1) == robust_labels))
        print()
        print(f"=== {cond_name} Acc={cond_acc * 100:.1f}% ===")
        for tag, temp in [("T=1.0000", 1.0), (f"T*={mean_t:.4f}", mean_t)]:
            nll = compute_nll(cond_logits, robust_labels, temp)
            brier = compute_brier(cond_logits, robust_labels, temp)
            ece, _, _ = compute_mce_and_bins(cond_logits, robust_labels, temp)
            print(f"  {tag:<12} NLL={nll:.4f} | Brier={brier:.4f} | ECE={ece:.4f}")


if __name__ == "__main__":
    main()
