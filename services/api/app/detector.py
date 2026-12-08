"""Loads every VoiceGuard model version (models/v1, v2, v3, ablations/*) and scores audio.

All versions share ONE frozen encoder and differ only in the small classifier head, so a clip is
encoded once and any head (or all of them) can score it at almost no extra cost.

Pipeline (must match the Kaggle job K2 that produced the training embeddings):
  any audio -> 16 kHz mono (voiceguard.preprocess.load_audio, ffmpeg fallback)
            -> canonical pp-1.0 (trim silence, RMS -23 dBFS, first 4 s)
            -> per-clip zero mean / unit variance (torch std, eps 1e-7)
            -> frozen facebook/wav2vec2-base, hidden_states[layer], mean over time
            -> StandardScaler + LogisticRegression  -> decision_function = score (higher = fake)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from voiceguard.preprocess import PREPROCESS_VERSION, TARGET_SR, audio_stats, canonical, load_audio

MAX_SECONDS = 30.0  # architecture.md: uploads longer than 30 s are rejected

# Short human-readable descriptions for the UI (anything not listed falls back to config "trained_on")
DESCRIPTIONS = {
    "v1": "Baseline: ASVspoof 2019 LA only (in production)",
    "v2": "Candidate: + Piper & Kokoro fakes (passed R1–R4)",
    "v3": "Ablation: v2 + accented speakers (fairness)",
    "ablations/e3_piper_k150": "Ablation: + 150 Piper fakes",
    "ablations/e3_piper_k472": "Ablation: + 472 Piper fakes",
    "ablations/e3_kokoro_k472": "Ablation: + 472 Kokoro fakes",
}


@dataclass
class ModelHead:
    model_id: str          # folder name relative to models/, e.g. "v1", "ablations/e3_piper_k150"
    version: str           # "version" from config.json
    config: dict
    clf: object
    threshold: float       # the model's own policy-A threshold (models/README.md)
    description: str = ""

    def score(self, emb: np.ndarray) -> float:
        return float(self.clf.decision_function(emb[None])[0])


@dataclass
class Prediction:
    model_id: str
    model_version: str
    score: float          # decision_function, higher = fake; thresholds apply to this
    p_spoof: float        # sigmoid(score); NOT a calibrated probability
    decision: str         # "real" | "fake" | "uncertain"
    threshold: float
    threshold_low: float


@dataclass
class Analysis:
    predictions: list[Prediction]
    duration_s: float
    stats: dict
    encoder_ms: float     # preprocessing + encoder (shared by all heads)
    latency_ms: float     # preprocessing + encoder + all requested heads
    extra: dict = field(default_factory=dict)


class Wav2Vec2Encoder:
    """Frozen wav2vec2 that returns the mean-pooled hidden state of one layer."""

    def __init__(self, name: str, layer: int, random_weights: bool = False):
        import torch
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        self.torch = torch
        torch.set_num_threads(int(os.getenv("TORCH_THREADS", os.cpu_count() or 1)))
        if random_weights:  # offline testing only: same architecture, meaningless outputs
            self.model = Wav2Vec2Model(Wav2Vec2Config())
        else:
            self.model = Wav2Vec2Model.from_pretrained(name)
        self.model.eval()
        self.name, self.layer = name, layer
        self._lock = threading.Lock()  # one forward pass at a time; scale with replicas

    def __call__(self, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        inp = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]
        inp = (inp - inp.mean(1, keepdim=True)) / (inp.std(1, keepdim=True) + 1e-7)
        with self._lock, torch.inference_mode():
            hs = self.model(inp, output_hidden_states=True).hidden_states
        return hs[self.layer].mean(1)[0].numpy().astype(np.float32)


def discover_models(models_root: Path) -> list[Path]:
    """Every folder under models/ that has config.json + model.joblib (v1 first)."""
    dirs = [p.parent for p in models_root.rglob("config.json") if (p.parent / "model.joblib").exists()]
    return sorted(dirs, key=lambda d: (d.relative_to(models_root).parts[0] == "ablations", str(d)))


class Detector:
    def __init__(self, models_root: str | Path, default_model: str | None = None, encoder=None,
                 uncertain_margin: float | None = None):
        self.models_root = Path(models_root)
        self.heads: dict[str, ModelHead] = {}
        for d in discover_models(self.models_root):
            cfg = json.loads((d / "config.json").read_text())
            mid = d.relative_to(self.models_root).as_posix()
            if cfg.get("preprocess_version") != PREPROCESS_VERSION:
                raise RuntimeError(f"{mid}: model expects {cfg.get('preprocess_version')}, code has {PREPROCESS_VERSION}")
            self.heads[mid] = ModelHead(
                model_id=mid, version=cfg["version"], config=cfg, clf=joblib.load(d / "model.joblib"),
                threshold=float(cfg["thresholds"]["policy_A_1pct_fpr_on_asv_calib"]),
                description=DESCRIPTIONS.get(mid, cfg.get("trained_on", "")),
            )
        if not self.heads:
            raise RuntimeError(f"no models found under {self.models_root}")
        encs = {(h.config["encoder"], int(h.config["layer"])) for h in self.heads.values()}
        if len(encs) != 1:
            raise RuntimeError(f"all models must share one encoder/layer, found {encs}")
        (enc_name, layer), = encs

        self.default_model = default_model or os.getenv("DEFAULT_MODEL", "v1")
        if self.default_model not in self.heads:
            raise RuntimeError(f"DEFAULT_MODEL={self.default_model!r} not in {list(self.heads)}")
        self.uncertain_margin = float(os.getenv("UNCERTAIN_MARGIN", "0") if uncertain_margin is None
                                      else uncertain_margin)
        self.encoder = encoder or Wav2Vec2Encoder(
            enc_name, layer, random_weights=os.getenv("VOICEGUARD_RANDOM_ENCODER") == "1")

    # -- decisions -------------------------------------------------------------------------------
    def head(self, model_id: str | None) -> ModelHead:
        mid = model_id or self.default_model
        if mid not in self.heads:
            raise KeyError(f"unknown model {mid!r}; available: {list(self.heads)}")
        return self.heads[mid]

    def decide(self, head: ModelHead, score: float) -> str:
        if score >= head.threshold:
            return "fake"
        if score < head.threshold - self.uncertain_margin:
            return "real"
        return "uncertain"  # only possible when UNCERTAIN_MARGIN > 0

    def _predict_head(self, head: ModelHead, emb: np.ndarray) -> Prediction:
        s = head.score(emb)
        return Prediction(
            model_id=head.model_id, model_version=head.version, score=s,
            p_spoof=1 / (1 + math.exp(-max(min(s, 50.0), -50.0))),
            decision=self.decide(head, s), threshold=head.threshold,
            threshold_low=head.threshold - self.uncertain_margin,
        )

    # -- scoring ---------------------------------------------------------------------------------
    def analyze_array(self, x: np.ndarray, model_ids: list[str] | None = None) -> Analysis:
        """Score with the given models (default model if None; all models if ["all"])."""
        if model_ids == ["all"]:
            heads = list(self.heads.values())
        else:
            heads = [self.head(m) for m in (model_ids or [None])]  # KeyError on unknown ids
        duration = len(x) / TARGET_SR
        if duration > MAX_SECONDS:
            raise ValueError(f"audio is {duration:.1f} s; the limit is {MAX_SECONDS:.0f} s")
        if duration < 0.1 or not np.any(x):
            raise ValueError("audio is empty or silent")
        t0 = time.perf_counter()
        stats = audio_stats(x)
        emb = self.encoder(canonical(x))
        t_enc = time.perf_counter()
        preds = [self._predict_head(h, emb) for h in heads]
        t1 = time.perf_counter()
        return Analysis(predictions=preds, duration_s=duration, stats=stats,
                        encoder_ms=(t_enc - t0) * 1000, latency_ms=(t1 - t0) * 1000)

    def analyze_file(self, path: str, model_ids: list[str] | None = None) -> Analysis:
        try:
            x = load_audio(path)
        except Exception:
            x = _ffmpeg_decode(path)  # e.g. webm/opus from browser recorders
        return self.analyze_array(x, model_ids)


def _ffmpeg_decode(path: str) -> np.ndarray:
    """Fallback decoder for formats libsndfile cannot read; returns 16 kHz mono float32."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-t", str(MAX_SECONDS + 1),
             "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "pipe:1"],
            capture_output=True, check=True, timeout=30,
        ).stdout
    except (FileNotFoundError, subprocess.SubprocessError) as e:
        raise ValueError("could not decode audio (unsupported or corrupt file)") from e
    x = np.frombuffer(out, dtype=np.float32)
    if len(x) == 0:
        raise ValueError("could not decode audio (unsupported or corrupt file)")
    return x.copy()
