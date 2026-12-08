"""Evaluation metrics.

Conventions (used by every function here):
  y: 1 = spoof (fake, the "positive" class), 0 = bona fide (real)
  s: score, higher = more likely fake
  decision at threshold t: predict fake  <=>  s >= t
  FPR = share of REAL recordings flagged as fake (false alarms)
  TPR = share of FAKE recordings detected; FNR = 1 - TPR (missed fakes)
"""
from __future__ import annotations

import numpy as np


def _check(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if y.shape != s.shape:
        raise ValueError("y and s must have the same shape")
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("need both real (0) and fake (1) samples")
    return y, s


def roc_points(y, s):
    """Return (fpr, tpr, thresholds) over all distinct thresholds, from strictest to loosest.

    thresholds[0] = +inf (nothing flagged). Decision rule: fake if s >= threshold.
    """
    y, s = _check(y, s)
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    last_of_tie = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[last_of_tie]
    fps = np.cumsum(1 - y_sorted)[last_of_tie]
    tpr = np.r_[0.0, tps / y.sum()]
    fpr = np.r_[0.0, fps / (len(y) - y.sum())]
    thr = np.r_[np.inf, s_sorted[last_of_tie]]
    return fpr, tpr, thr


def eer(y, s):
    """Equal error rate (in %, 0-100) and the threshold where FPR and FNR are closest."""
    fpr, tpr, thr = roc_points(y, s)
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2 * 100), float(thr[i])


def threshold_at_fpr(y, s, target_fpr: float = 0.01) -> float:
    """Loosest threshold whose FPR on (y, s) is <= target_fpr (maximizes TPR under the FPR budget)."""
    fpr, _, thr = roc_points(y, s)
    ok = np.where(fpr <= target_fpr + 1e-12)[0]
    return float(thr[ok[-1]])


def rates_at_threshold(y, s, threshold: float) -> dict:
    """FPR / TPR / FNR (in %) when the decision threshold is fixed in advance."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pred = s >= threshold
    out = {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum())}
    out["fpr"] = float(pred[y == 0].mean() * 100) if out["n_real"] else float("nan")
    out["tpr"] = float(pred[y == 1].mean() * 100) if out["n_fake"] else float("nan")
    out["fnr"] = 100 - out["tpr"] if out["n_fake"] else float("nan")
    return out


def tpr_at_fpr(y, s, target_fpr: float = 0.01) -> float:
    """Benchmark (oracle) version: threshold chosen on the same data. In %."""
    t = threshold_at_fpr(y, s, target_fpr)
    return rates_at_threshold(y, s, t)["tpr"]


def bootstrap_ci(fn, y, s, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05, groups=None):
    """Percentile bootstrap CI of fn(y, s). If groups (e.g. speaker ids) is given, resample groups."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    if groups is None:
        idx_all = np.arange(len(y))
        for _ in range(n_boot):
            idx = rng.choice(idx_all, len(idx_all), replace=True)
            try:
                vals.append(fn(y[idx], s[idx]))
            except ValueError:
                continue
    else:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        members = {g: np.where(groups == g)[0] for g in uniq}
        for _ in range(n_boot):
            pick = rng.choice(uniq, len(uniq), replace=True)
            idx = np.concatenate([members[g] for g in pick])
            try:
                vals.append(fn(y[idx], s[idx]))
            except ValueError:
                continue
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]          # resamples without the needed class give nan
    if len(vals) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))
