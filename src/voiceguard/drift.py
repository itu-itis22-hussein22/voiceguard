"""Label-free drift signals and a simple alarm protocol.

Every signal compares a window of recent requests with a fixed reference window and returns one
number where larger = "more different from the reference". Alarm thresholds are calibrated on
no-drift streams, so the signals do not need to be on the same scale.

Inputs per request: embedding (1-D array), detector score (higher = fake), audio statistics.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STAT_COLUMNS = ["duration_s", "silence_ratio", "rms_dbfs", "rolloff99_hz", "est_snr_db"]
SIGNALS = ["c2st_auc", "novelty_rate", "score_ks", "pred_fake_shift", "stats_psi"]


class ReferenceModel:
    """Everything that is fitted once on the reference window."""

    def __init__(self, emb: np.ndarray, scores: np.ndarray, stats: np.ndarray, threshold: float,
                 n_components: int = 32, k: int = 10, novelty_quantile: float = 0.99, seed: int = 0):
        self.k = k
        self.threshold = threshold
        self.rng = np.random.default_rng(seed)
        self.scaler = StandardScaler().fit(emb)
        n_comp = min(n_components, emb.shape[0] - 1, emb.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=seed).fit(self.scaler.transform(emb))
        self.z_ref = self.pca.transform(self.scaler.transform(emb))
        self.nn = NearestNeighbors(n_neighbors=k + 1).fit(self.z_ref)
        d, _ = self.nn.kneighbors(self.z_ref)              # first neighbour is the point itself
        self.novelty_cut = float(np.quantile(d[:, 1:].mean(axis=1), novelty_quantile))
        self.scores = np.asarray(scores, dtype=float)
        self.pred_fake_rate = float((self.scores >= threshold).mean())
        self.stats = np.asarray(stats, dtype=float)
        self.edges = [np.unique(np.quantile(self.stats[:, j], np.linspace(0, 1, 11)))
                      for j in range(self.stats.shape[1])]

    # --- individual signals -------------------------------------------------------------------
    def c2st_auc(self, emb: np.ndarray, seed: int = 0) -> float:
        """Classifier two-sample test: can a classifier tell window from reference? 0.5 = no.
        `seed` makes the reference subsample and CV split reproducible per window."""
        rng = np.random.default_rng(seed)
        z_w = self.pca.transform(self.scaler.transform(emb))
        idx = rng.choice(len(self.z_ref), size=min(len(z_w), len(self.z_ref)), replace=False)
        x = np.vstack([self.z_ref[idx], z_w])
        y = np.r_[np.zeros(len(idx)), np.ones(len(z_w))]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(rng.integers(1 << 30)))
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        p = cross_val_predict(clf, x, y, cv=cv, method="decision_function")
        return float(roc_auc_score(y, p))

    def novelty_rate(self, emb: np.ndarray) -> float:
        """Share of requests that are far from every reference request (kNN distance)."""
        z_w = self.pca.transform(self.scaler.transform(emb))
        d, _ = self.nn.kneighbors(z_w, n_neighbors=self.k)
        return float((d.mean(axis=1) > self.novelty_cut).mean())

    def score_ks(self, scores: np.ndarray) -> float:
        return float(ks_2samp(self.scores, scores).statistic)

    def pred_fake_shift(self, scores: np.ndarray) -> float:
        """Change in the share of requests flagged as fake (absolute difference)."""
        return float(abs((np.asarray(scores) >= self.threshold).mean() - self.pred_fake_rate))

    def stats_psi(self, stats: np.ndarray) -> float:
        """Largest population stability index over the audio statistics."""
        stats = np.asarray(stats, dtype=float)
        out = []
        for j, edges in enumerate(self.edges):
            if len(edges) < 3:
                continue
            ref = np.histogram(np.clip(self.stats[:, j], edges[0], edges[-1]), edges)[0] / len(self.stats)
            cur = np.histogram(np.clip(stats[:, j], edges[0], edges[-1]), edges)[0] / len(stats)
            ref, cur = ref + 1e-4, cur + 1e-4
            out.append(float(np.sum((cur - ref) * np.log(cur / ref))))
        return max(out) if out else 0.0

    def all_signals(self, emb, scores, stats, seed: int = 0) -> dict:
        return {
            "c2st_auc": self.c2st_auc(emb, seed),
            "novelty_rate": self.novelty_rate(emb),
            "score_ks": self.score_ks(scores),
            "pred_fake_shift": self.pred_fake_shift(scores),
            "stats_psi": self.stats_psi(stats),
        }


def window_signals(ref: ReferenceModel, emb, scores, stats, window: int, seed: int = 0) -> list[dict]:
    """Signals for consecutive, non-overlapping windows of a stream (reproducible given `seed`)."""
    out = []
    for w, start in enumerate(range(0, len(scores) - window + 1, window)):
        sl = slice(start, start + window)
        out.append({"window": w, "end": start + window,
                    **ref.all_signals(emb[sl], scores[sl], stats[sl], seed=seed * 1000 + w)})
    return out


def calibrate_thresholds(control_windows: list[dict], quantile: float = 0.99) -> dict:
    """Alarm threshold per signal = quantile of that signal over all windows of no-drift streams."""
    return {s: float(np.quantile([w[s] for w in control_windows], quantile)) for s in SIGNALS}


def alarm_events(windows: list[dict], signal: str, threshold: float, consecutive: int = 2,
                 start_after: int | None = None) -> list[int]:
    """All alarm events of a stream: an alarm fires when `consecutive` windows in a row exceed the
    threshold; the counter then resets, so a persistent shift fires again every `consecutive` windows.
    Returns stream positions (request index at the end of the firing window). With `start_after`, only
    windows that end after that position are considered and the counter starts fresh there, so the
    minimum possible delay is consecutive * window."""
    run, events = 0, []
    for w in windows:
        if start_after is not None and w["end"] <= start_after:
            continue
        run = run + 1 if w[signal] > threshold else 0
        if run >= consecutive:
            events.append(w["end"])
            run = 0
    return events


def first_alarm(windows: list[dict], signal: str, threshold: float, consecutive: int = 2,
                start_after: int | None = None):
    """Position of the first alarm event (see alarm_events), or None."""
    ev = alarm_events(windows, signal, threshold, consecutive, start_after)
    return ev[0] if ev else None
