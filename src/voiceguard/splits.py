"""Deterministic, speaker-disjoint data splits (single source of truth for every experiment).

Rules:
  * Splits are by speaker (and therefore by source sentence for our own TTS data).
  * Final test splits are never used to choose models, layers, thresholds or acceptance rules.
  * Everything is seeded (SPLIT_SEED) so every teammate gets identical splits.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

SPLIT_SEED = 2026


def _stable_rank(keys, seed: int = SPLIT_SEED) -> np.ndarray:
    """Deterministic pseudo-random order that does not depend on numpy/pandas versions."""
    return np.array([int(hashlib.sha256(f"{seed}:{k}".encode()).hexdigest()[:12], 16) for k in keys])


def assign_by_speaker(speakers: pd.Series, parts: dict[str, float], strata: pd.Series | None = None,
                      seed: int = SPLIT_SEED) -> pd.Series:
    """Assign each speaker to a named part with the given fractions; optional stratification
    (e.g. gender or native language) is done per stratum. Returns a split name per row."""
    names = list(parts)
    fracs = np.array([parts[n] for n in names], dtype=float)
    fracs = fracs / fracs.sum()
    spk = pd.DataFrame({"speaker": speakers.astype(str).values})
    spk["stratum"] = strata.astype(str).values if strata is not None else "all"
    table = spk.drop_duplicates("speaker").copy()
    # strata too small to be split sensibly (e.g. languages with one speaker) are pooled together,
    # otherwise rounding would send all of them to the same part
    sizes = table.stratum.value_counts()
    rare = set(sizes[sizes < 2 * len(names)].index)
    table.loc[table.stratum.isin(rare), "stratum"] = "__pooled_rare__"
    out = {}
    for _, g in table.groupby("stratum"):
        g = g.assign(rank=_stable_rank(g.speaker, seed)).sort_values("rank")
        bounds = np.floor(np.cumsum(fracs) * len(g) + 0.5).astype(int)   # half-up, not banker's rounding
        start = 0
        for name, end in zip(names, bounds):
            for s in g.speaker.iloc[start:end]:
                out[s] = name
            start = end
    return spk.speaker.map(out)


# ---- the concrete split plan (see docs/INTERIM_PLAN.md, section 3) -----------------------------

ASV_DEV_PARTS = {"asv_calib": 0.5, "asv_val": 0.5}                 # ASVspoof dev, by speaker
ITW_PARTS = {"itw_stream": 0.5, "itw_test": 0.5}                   # In-the-Wild, by speaker
LIB_PARTS = {"lib_ref": 0.25, "lib_adapt": 0.25, "lib_calib": 0.125, "lib_val": 0.125, "lib_test": 0.25}
SAA_PARTS = {"saa_val": 0.5, "saa_test": 0.5}                      # Speech Accent Archive, by speaker
DRIFT_PARTS = {"drift_ref": 0.5, "drift_live": 0.5}                # LibriSpeech dev/test-other, by speaker

# TTS voices: "seen" voices are used for adaptation / calibration / validation / drift streams,
# "unseen" voices appear only in lib_test (to test generalization to new voices).
PIPER_SEEN = ["en_US-lessac-medium", "en_US-amy-medium", "en_GB-alan-medium"]
PIPER_UNSEEN = ["en_US-ryan-high", "en_GB-jenny_dioco-medium"]
KOKORO_SEEN = ["af_heart", "am_michael", "bf_emma"]
KOKORO_UNSEEN = ["af_bella", "am_fenrir", "bm_george"]
