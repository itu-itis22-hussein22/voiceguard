"""K7 — export the single-generator adaptation models of E3 as artifacts (no new experiment).

E3 (K3) evaluated these models but only kept their scores. This job refits them with the same data and
code path and saves each one with its thresholds and test metrics:
  e3_piper_k472   v1 data + all 472 Piper fakes (seen voices) + 472 real LibriSpeech (lib_adapt)
  e3_kokoro_k472  v1 data + all 472 Kokoro fakes + 472 real LibriSpeech
  e3_piper_k150   v1 data + 150 Piper fakes + 150 real, seed 0 (the model used in E4)
Sampling is identical to run_adapt() in k3_experiments.py (rng seed = seed * 1000 + k).
"""
import joblib
import numpy as np
import pandas as pd
import sklearn as _sk
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from voiceguard.metrics import eer, rates_at_threshold, threshold_at_fpr

LAYER = 4
metas, embs = [], []
for part in ["asv", "other"]:
    metas.append(pd.read_csv(find_inputs(f"meta_{part}.csv")[0], low_memory=False))
    embs.append(np.load(find_inputs(f"emb_{part}_L{LAYER}.npy")[0]))
M = pd.concat(metas, ignore_index=True)
E = np.vstack(embs)
keep = M["ok"].astype(str).str.lower().eq("true").values
M, E = M[keep].reset_index(drop=True), E[keep].astype(np.float32)
M["generator"] = M["generator"].fillna("").astype(str)
M["voice_seen"] = M["voice_seen"].astype(str).str.lower().eq("true")
y = M.label.astype(int).values


def sel(**kw):
    m = np.ones(len(M), bool)
    for k, v in kw.items():
        m &= M[k].isin(v if isinstance(v, (list, tuple, set)) else [v]).values
    return m


def fit(X_, y_):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)).fit(X_, y_)


real_lib_test = sel(split="lib_test", label=0)
TESTS = {"asv_eval": sel(split="asv_eval"), "itw_test": sel(split="itw_test")}
for g in ["piper", "kokoro"]:
    for seen in [True, False]:
        TESTS[f"lib_test_{g}_{'seen' if seen else 'unseen'}"] = real_lib_test | (
            sel(split="lib_test", label=1, generator=g) & (M.voice_seen.values == seen))
tr = sel(split="asv_train")
pool_real = np.where(sel(split="lib_adapt", label=0))[0]
report = {}
for name, gen, k, seed in [("e3_piper_k472", "piper", 500, 0), ("e3_kokoro_k472", "kokoro", 500, 0),
                           ("e3_piper_k150", "piper", 150, 0)]:
    pool = np.where(sel(split="lib_adapt", label=1, generator=gen) & M.voice_seen.values)[0]
    rng = np.random.default_rng(seed * 1000 + k)
    f_idx = rng.choice(pool, min(k, len(pool)), replace=False)
    r_idx = rng.choice(pool_real, min(k, len(pool_real)), replace=False)
    clf = fit(np.vstack([E[tr], E[f_idx], E[r_idx]]), np.r_[y[tr], np.ones(len(f_idx), int), np.zeros(len(r_idx), int)])
    s = clf.decision_function(E)
    a, lc = sel(split="asv_calib"), sel(split="lib_calib")
    tA = threshold_at_fpr(y[a], s[a], 0.01)
    thr = {"A": tA, "B": max(tA, threshold_at_fpr(y[lc], s[lc], 0.01))}
    metrics = {}
    for n, m in TESTS.items():
        metrics[n] = {"eer": eer(y[m], s[m])[0], **{pol: rates_at_threshold(y[m], s[m], thr[pol]) for pol in "AB"}}
    d = os.path.join(OUT_DIR, name)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    json.dump({"model_name": "voiceguard-detector", "version": name, "encoder": "facebook/wav2vec2-base",
               "layer": LAYER, "preprocess_version": M.preprocess_version.iloc[0],
               "classifier": "StandardScaler + LogisticRegression(C=0.1, class_weight=balanced)",
               "score_convention": "decision_function; higher = fake",
               "thresholds": {"policy_A_1pct_fpr_on_asv_calib": thr["A"],
                              "policy_B_strictest_of_asv_and_lib_calib": thr["B"]},
               "trained_on": f"ASVspoof 2019 LA train ({int(tr.sum())}) + {len(f_idx)} {gen} fakes (seen voices) + "
                             f"{len(r_idx)} real LibriSpeech (lib_adapt), sampling seed {seed}",
               "sklearn_version": _sk.__version__}, open(os.path.join(d, "config.json"), "w"), indent=1)
    json.dump(metrics, open(os.path.join(d, "metrics.json"), "w"), indent=1, default=float)
    report[name] = {n: round(v["eer"], 2) for n, v in metrics.items()}
    log(name, report[name])
save_json("k7_report.json", report)
log("DONE")
