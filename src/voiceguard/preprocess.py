"""Canonical audio preprocessing, shared by training, evaluation and the prediction service.

Any change here changes the model input, so bump PREPROCESS_VERSION and recompute embeddings.
"""
from __future__ import annotations

import numpy as np

PREPROCESS_VERSION = "pp-1.0"
TARGET_SR = 16_000
WINDOW_SAMPLES = 64_000          # 4 s at 16 kHz; model input is the first 4 s after trimming
TRIM_TOP_DB = 40.0               # frames more than 40 dB below the loudest frame count as silence
TARGET_RMS_DBFS = -23.0          # RMS loudness target (not LUFS)
MIN_TRIMMED_SAMPLES = 1_600      # if trimming leaves < 0.1 s, keep the untrimmed signal


def load_audio(path: str) -> np.ndarray:
    """Read any file soundfile/librosa can decode, return mono float32 at 16 kHz."""
    import soundfile as sf

    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:  # e.g. mp3 / webm on older libsndfile: fall back to librosa (ffmpeg)
        import librosa

        x, sr = librosa.load(path, sr=None, mono=True)
        x = x.astype(np.float32)
    if sr != TARGET_SR:
        import librosa

        x = librosa.resample(x, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
    return x


def trim_silence(x: np.ndarray, top_db: float = TRIM_TOP_DB) -> np.ndarray:
    """Remove leading and trailing silence (same call as in the feasibility runs)."""
    import librosa

    xt, _ = librosa.effects.trim(x, top_db=top_db)
    return xt if len(xt) >= MIN_TRIMMED_SAMPLES else x


def normalize_rms(x: np.ndarray, target_dbfs: float = TARGET_RMS_DBFS) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    gain = 10 ** (target_dbfs / 20) / (rms + 1e-8)
    return np.clip(x * gain, -1.0, 1.0).astype(np.float32)


def fixed_window(x: np.ndarray, n: int = WINDOW_SAMPLES) -> np.ndarray:
    """First n samples; shorter signals are repeated (tiled) up to n samples."""
    if len(x) >= n:
        return x[:n]
    reps = n // max(len(x), 1) + 1
    return np.tile(x, reps)[:n]


def canonical(x: np.ndarray) -> np.ndarray:
    """Full canonical pipeline on a 16 kHz mono signal: trim -> RMS normalize -> 4 s window."""
    return fixed_window(normalize_rms(trim_silence(x)))


def audio_stats(x: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Cheap per-recording statistics used for validation, drift monitoring and fairness controls.

    Computed on the signal BEFORE trimming/normalization (that is what arrives at the service).
    est_snr_db is a rough estimate: loudest-frame energy percentile minus quietest-frame percentile.
    """
    x = x.astype(np.float64)
    hop, win = int(0.010 * sr), int(0.025 * sr)
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    e_db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    voiced = e_db > (e_db.max() - TRIM_TOP_DB)
    spec = np.abs(np.fft.rfft(x[: sr * 4])) ** 2
    freqs = np.fft.rfftfreq(min(len(x), sr * 4), 1 / sr)
    cum = np.cumsum(spec) / (spec.sum() + 1e-12)
    return {
        "duration_s": len(x) / sr,
        "silence_ratio": float(1 - voiced.mean()),
        "rms_dbfs": float(10 * np.log10(np.mean(x ** 2) + 1e-12)),
        "peak": float(np.max(np.abs(x))),
        "rolloff99_hz": float(freqs[min(np.searchsorted(cum, 0.99), len(freqs) - 1)]),
        "est_snr_db": float(np.percentile(e_db, 95) - np.percentile(e_db, 10)),
    }
