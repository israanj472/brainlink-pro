
"""Extraction Log-STFT à partir des signaux EEG bruts."""
from __future__ import annotations
import numpy as np
from scipy import signal
from typing import List, Tuple

from .config import FS_RAW, STFT_NPERSEG, STFT_NOVERLAP, STFT_NFFT, STFT_FMAX


def compute_log_stft(sig: np.ndarray, fs: int = FS_RAW,
                     nperseg: int = STFT_NPERSEG,
                     noverlap: int = STFT_NOVERLAP,
                     nfft: int = STFT_NFFT,
                     fmax: float = STFT_FMAX) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule le spectrogramme Log-STFT.

    Retourne (S_log, freqs, times) où S_log a la forme (n_freqs, n_times).
    """
    sig = np.asarray(sig, dtype=float)
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    if sig.size < nperseg:
        # pad
        pad = nperseg - sig.size
        sig = np.pad(sig, (0, pad), mode='constant')
    freqs, times, Zxx = signal.stft(sig, fs=fs, window='hann', nperseg=nperseg,
                                    noverlap=noverlap, nfft=nfft, boundary=None)
    mag = np.abs(Zxx)
    # limit frequency band
    mask = freqs <= fmax
    freqs = freqs[mask]
    mag = mag[mask, :]
    S_log = np.log10(mag + 1e-8)
    return S_log, freqs, times


def compute_log_stft_batch(signals: List[np.ndarray], fs: int = FS_RAW,
                           target_shape: Tuple[int, int] = (64, 64)) -> np.ndarray:
    """Calcule des spectrogrammes Log-STFT et les redimensionne à une taille fixe.

    Retourne array (n_samples, 1, H, W).
    """
    from scipy.ndimage import zoom
    out = []
    for sig in signals:
        S_log, _, _ = compute_log_stft(sig, fs=fs)
        # resize to target_shape
        h, w = S_log.shape
        th, tw = target_shape
        if h == 0 or w == 0:
            resized = np.zeros(target_shape, dtype=float)
        else:
            zoom_factors = (th / h, tw / w)
            resized = zoom(S_log, zoom_factors, order=1)
        # per-sample normalization
        m = np.mean(resized)
        s = np.std(resized) + 1e-8
        resized = (resized - m) / s
        out.append(resized.astype(np.float32))
    X = np.stack(out, axis=0)  # (N, H, W)
    X = X[:, None, :, :]       # (N, 1, H, W)
    return X


def stft_feature_vector(sig: np.ndarray, fs: int = FS_RAW) -> np.ndarray:
    """Version compacte: stats par bande de fréquence sur le spectrogramme log (pour modèles classiques)."""
    S_log, freqs, _ = compute_log_stft(sig, fs=fs)
    # aggregate over time: mean/std per frequency bin, then pool into bands
    if S_log.size == 0:
        return np.zeros(32, dtype=float)
    mean_t = np.mean(S_log, axis=1)
    std_t = np.std(S_log, axis=1)
    # split into 8 freq bands
    n = len(mean_t)
    bins = np.array_split(np.arange(n), min(8, n))
    feats = []
    for b in bins:
        if len(b) == 0:
            feats.extend([0.0, 0.0])
        else:
            feats.append(float(np.mean(mean_t[b])))
            feats.append(float(np.mean(std_t[b])))
    # global
    feats.extend([float(np.mean(mean_t)), float(np.std(mean_t)), float(np.max(mean_t)), float(np.min(mean_t))])
    return np.array(feats, dtype=float)
