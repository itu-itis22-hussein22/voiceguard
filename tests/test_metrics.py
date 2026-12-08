import numpy as np
import pandas as pd
import pytest

from voiceguard.metrics import bootstrap_ci, eer, rates_at_threshold, threshold_at_fpr, tpr_at_fpr
from voiceguard.splits import assign_by_speaker


def test_eer_perfect_separation():
    y = np.r_[np.zeros(100), np.ones(100)]
    s = np.r_[np.zeros(100), np.ones(100)]  # fakes score higher
    e, t = eer(y, s)
    assert e == pytest.approx(0.0)
    assert rates_at_threshold(y, s, t)["fpr"] == 0.0


def test_eer_inverted_scores_is_100():
    y = np.r_[np.zeros(50), np.ones(50)]
    s = np.r_[np.ones(50), np.zeros(50)]  # wrong direction
    assert eer(y, s)[0] == pytest.approx(100.0)


def test_eer_random_is_about_50():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20000)
    s = rng.normal(size=20000)
    assert abs(eer(y, s)[0] - 50) < 2


def test_threshold_at_fpr_respects_budget():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(5000), np.ones(5000)]
    s = np.r_[rng.normal(0, 1, 5000), rng.normal(2, 1, 5000)]
    t = threshold_at_fpr(y, s, 0.01)
    r = rates_at_threshold(y, s, t)
    assert r["fpr"] <= 1.0 + 1e-9
    assert r["tpr"] > 30  # d' = 2 gives roughly 37% TPR at 1% FPR
    assert tpr_at_fpr(y, s, 0.01) == pytest.approx(r["tpr"])


def test_ties_are_handled():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.5, 0.5, 0.5, 0.5])
    e, _ = eer(y, s)
    assert 0 <= e <= 100


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(500), np.ones(500)]
    s = np.r_[rng.normal(0, 1, 500), rng.normal(1.5, 1, 500)]
    point = eer(y, s)[0]
    lo, hi = bootstrap_ci(lambda a, b: eer(a, b)[0], y, s, n_boot=200)
    assert lo <= point <= hi


def test_splits_are_deterministic_and_speaker_disjoint():
    df = pd.DataFrame({"speaker": [f"s{i // 5}" for i in range(400)]})
    a = assign_by_speaker(df.speaker, {"x": 0.5, "y": 0.25, "z": 0.25})
    b = assign_by_speaker(df.speaker, {"x": 0.5, "y": 0.25, "z": 0.25})
    assert (a == b).all()
    assert df.assign(p=a).groupby("speaker").p.nunique().max() == 1
    counts = df.assign(p=a).drop_duplicates("speaker").p.value_counts()
    assert counts["x"] == 40 and counts["y"] == 20 and counts["z"] == 20


def test_rare_strata_are_not_all_sent_to_one_part():
    # 30 languages with a single speaker each + one big language
    spk = [f"r{i}" for i in range(30)] + [f"e{i}" for i in range(40)]
    lang = [f"lang{i}" for i in range(30)] + ["english"] * 40
    df = pd.DataFrame({"speaker": spk, "lang": lang})
    part = assign_by_speaker(df.speaker, {"val": 0.5, "test": 0.5}, strata=df.lang)
    rare_parts = part[:30].value_counts()
    assert rare_parts.get("val", 0) == 15 and rare_parts.get("test", 0) == 15
