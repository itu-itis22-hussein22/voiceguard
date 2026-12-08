import numpy as np

from voiceguard.drift import ReferenceModel, alarm_events, calibrate_thresholds, first_alarm, window_signals


def _traffic(rng, n, shift=0.0, frac=1.0, dim=48):
    """Synthetic requests: a fraction `frac` of them is shifted in embedding space."""
    emb = rng.normal(size=(n, dim))
    k = int(n * frac)
    emb[:k, :5] += shift
    scores = rng.normal(-2, 1, size=n)
    stats = rng.normal(size=(n, 5))
    return emb, scores, stats


def test_no_drift_signals_are_near_null():
    rng = np.random.default_rng(0)
    e, s, st = _traffic(rng, 1000)
    ref = ReferenceModel(e, s, st, threshold=0.0)
    e2, s2, st2 = _traffic(rng, 200)
    sig = ref.all_signals(e2, s2, st2)
    assert 0.3 < sig["c2st_auc"] < 0.7
    assert sig["novelty_rate"] < 0.06
    assert sig["score_ks"] < 0.2
    assert sig["pred_fake_shift"] < 0.05


def test_strong_shift_is_detected_by_embedding_signals():
    rng = np.random.default_rng(1)
    e, s, st = _traffic(rng, 1000)
    ref = ReferenceModel(e, s, st, threshold=0.0)
    e2, s2, st2 = _traffic(rng, 200, shift=4.0, frac=0.5)
    sig = ref.all_signals(e2, s2, st2)
    # only half of the window is shifted, so the best achievable AUC is about 0.75
    assert sig["c2st_auc"] > 0.65
    assert sig["novelty_rate"] > 0.3


def test_alarm_protocol_end_to_end():
    rng = np.random.default_rng(2)
    e, s, st = _traffic(rng, 1000)
    ref = ReferenceModel(e, s, st, threshold=0.0, seed=2)
    control = []
    for _ in range(5):
        ce, cs, cst = _traffic(rng, 1200)
        control += window_signals(ref, ce, cs, cst, window=200)
    thr = calibrate_thresholds(control, quantile=0.99)
    # stream with a change after 600 requests
    pre = _traffic(rng, 600)
    post = _traffic(rng, 1200, shift=4.0, frac=0.3)
    stream = [np.concatenate([a, b]) for a, b in zip(pre, post)]
    wins = window_signals(ref, *stream, window=200)
    pos = first_alarm(wins, "novelty_rate", thr["novelty_rate"], consecutive=2)
    assert pos is not None and pos > 600


def test_alarm_events_reset_and_start_after():
    wins = [{"end": 200 * (i + 1), "x": v} for i, v in enumerate([5, 5, 0, 5, 5, 5, 5])]
    assert alarm_events(wins, "x", 1.0) == [400, 1000, 1400]
    # counting only after position 600: windows ending at 800.. -> run starts fresh
    assert alarm_events(wins, "x", 1.0, start_after=600) == [1000, 1400]
    assert first_alarm(wins, "x", 1.0, start_after=1200) is None


def test_c2st_is_reproducible_given_seed():
    rng = np.random.default_rng(3)
    e, s, st = _traffic(rng, 600)
    ref = ReferenceModel(e, s, st, threshold=0.0)
    w = _traffic(rng, 200, shift=1.0, frac=0.5)
    assert ref.c2st_auc(w[0], seed=7) == ref.c2st_auc(w[0], seed=7)
