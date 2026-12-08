"""K6 — E4b: accent mitigation. Train on v2's data + 80% of the Speech Accent Archive (real speech).

v2      = ASVspoof 2019 LA train + all lib_adapt Piper and Kokoro fakes (seen voices) + all lib_adapt real
v3      = v2's data + 80% of the Speech Accent Archive speakers (label real)
5-fold cross-validation over SAA speakers (stratified by native language): each fold trains v3 on 80% and
scores the held-out 20%, so every SAA speaker gets one out-of-fold score. v1 and v2 never see SAA.
Thresholds as before: policy A = 1% FPR on asv_calib, policy B = max(A, 1% FPR on lib_calib).
Other test sets (ASVspoof, In-the-Wild, LibriSpeech/TTS) are reported as the mean over the 5 fold models.

Outputs: k6_report.json, e4b_saa_by_language.csv, e4b_other_tests.csv, scores_saa_oof.csv.gz, model_v3/
Score convention: higher = fake.
"""
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from voiceguard.metrics import bootstrap_ci, eer, rates_at_threshold, threshold_at_fpr, tpr_at_fpr
from voiceguard.splits import assign_by_speaker

LAYER = 4
TARGET_FPR = 0.01
NBOOT = 30 if DRY_RUN else 1000
FOLDS = [f"fold{i}" for i in range(5)]
import sklearn as _sk
R = {"dry_run": DRY_RUN, "layer": LAYER, "versions": {"sklearn": _sk.__version__}}

# ---------------------------------------------------------------- load
metas, embs = [], []
for part in ["asv", "other"]:
    metas.append(pd.read_csv(find_inputs(f"meta_{part}.csv")[0], low_memory=False))
    embs.append(np.load(find_inputs(f"emb_{part}_L{LAYER}.npy")[0]))
M = pd.concat(metas, ignore_index=True)
E = np.vstack(embs)
assert len(E) == len(M)
keep = M["ok"].astype(str).str.lower().eq("true").values
M, E = M[keep].reset_index(drop=True), E[keep].astype(np.float32)
for c in ["generator", "voice", "native_language", "gender"]:
    M[c] = M[c].fillna("").astype(str) if c in M else ""
M["voice_seen"] = M["voice_seen"].astype(str).str.lower().eq("true") if "voice_seen" in M else False
M["speaker"] = M["speaker"].astype(str)
y = M.label.astype(int).values
spk = M.speaker.values
log("loaded", len(M))


def sel(**kw):
    m = np.ones(len(M), bool)
    for k, v in kw.items():
        m &= M[k].isin(v if isinstance(v, (list, tuple, set)) else [v]).values
    return m


def fit(Xtr, ytr):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)).fit(Xtr, ytr)


def thresholds(s):
    a, lc = sel(split="asv_calib"), sel(split="lib_calib")
    ta = threshold_at_fpr(y[a], s[a], TARGET_FPR)
    return {"A": ta, "B": max(ta, threshold_at_fpr(y[lc], s[lc], TARGET_FPR))}


def tts_set(split, gen, seen):
    return sel(split=split, label=1, generator=gen) & (M.voice_seen.values == seen)


LIB_TEST_REAL = sel(split="lib_test", label=0)
TEST_SETS = {
    "asv_eval": sel(split="asv_eval"), "itw_test": sel(split="itw_test"),
    "lib_test_piper_seen": LIB_TEST_REAL | tts_set("lib_test", "piper", True),
    "lib_test_piper_unseen": LIB_TEST_REAL | tts_set("lib_test", "piper", False),
    "lib_test_kokoro_seen": LIB_TEST_REAL | tts_set("lib_test", "kokoro", True),
    "lib_test_kokoro_unseen": LIB_TEST_REAL | tts_set("lib_test", "kokoro", False),
    "lib_test_all": sel(split="lib_test"),
}

# ---------------------------------------------------------------- folds over SAA speakers
SAA = sel(split=["saa_val", "saa_test"])
saa_idx = np.where(SAA)[0]
fold = pd.Series("", index=range(len(M)), dtype=object)
fold.iloc[saa_idx] = assign_by_speaker(M.speaker[SAA], {f: 0.2 for f in FOLDS},
                                       strata=M.native_language[SAA]).values
fold = fold.values
R["fold_sizes"] = pd.Series(fold[saa_idx]).value_counts().sort_index().to_dict()
log("folds", R["fold_sizes"])

# ---------------------------------------------------------------- v1, v2 (no SAA)
tr = sel(split="asv_train")
adapt_fake = np.where(sel(split="lib_adapt", label=1, generator=["piper", "kokoro"]) & M.voice_seen.values)[0]
adapt_real = np.where(sel(split="lib_adapt", label=0))[0]
base_idx = np.r_[np.where(tr)[0], adapt_fake, adapt_real]
clf_v1 = fit(E[tr], y[tr])
clf_v2 = fit(E[base_idx], y[base_idx])
scores = {"v1": clf_v1.decision_function(E), "v2": clf_v2.decision_function(E)}
thr = {"v1": thresholds(scores["v1"]), "v2": thresholds(scores["v2"])}
R["n_train"] = {"v1": int(tr.sum()), "v2": int(len(base_idx)), "v2_fakes": int(len(adapt_fake)),
                "v2_real_lib": int(len(adapt_real))}

# ---------------------------------------------------------------- v3: 5 folds
s_v3_oof = np.full(len(M), np.nan)
flag_v3 = {"A": np.full(len(M), np.nan), "B": np.full(len(M), np.nan)}
other_rows = []
for name in ["v1", "v2"]:
    for n, m in TEST_SETS.items():
        r = {"model": name, "fold": "-", "test_set": n, "eer": eer(y[m], scores[name][m])[0]}
        for pol in ["A", "B"]:
            rr = rates_at_threshold(y[m], scores[name][m], thr[name][pol])
            r[f"{pol}_fpr"], r[f"{pol}_tpr"] = rr["fpr"], rr["tpr"]
        other_rows.append(r)
for f in FOLDS:
    add = np.where(SAA & (fold != f))[0]
    test = SAA & (fold == f)
    idx = np.r_[base_idx, add]
    clf = fit(E[idx], y[idx])
    s = clf.decision_function(E)
    t = thresholds(s)
    s_v3_oof[test] = s[test]
    for pol in ["A", "B"]:
        flag_v3[pol][test] = (s[test] >= t[pol]).astype(float)
    for n, m in TEST_SETS.items():
        r = {"model": "v3", "fold": f, "test_set": n, "eer": eer(y[m], s[m])[0], "n_saa_train": len(add)}
        for pol in ["A", "B"]:
            rr = rates_at_threshold(y[m], s[m], t[pol])
            r[f"{pol}_fpr"], r[f"{pol}_tpr"] = rr["fpr"], rr["tpr"]
        other_rows.append(r)
    R.setdefault("v3_thresholds", {})[f] = t
    if f == FOLDS[0]:
        clf_v3_f0, thr_v3_f0, n_add_f0 = clf, t, len(add)
    log("fold", f, "SAA train", len(add), "test", int(test.sum()))
O = pd.DataFrame(other_rows)
O.to_csv(os.path.join(OUT_DIR, "e4b_other_tests.csv"), index=False)
OS = O.groupby(["model", "test_set"])[["eer", "A_fpr", "A_tpr", "B_fpr", "B_tpr"]].agg(["mean", "std"]).round(2)
OS.columns = [f"{a}_{b}" for a, b in OS.columns]
R["other_tests_summary"] = OS.reset_index().to_dict(orient="records")
save_json("k6_report.json", R)

# ---------------------------------------------------------------- fairness on SAA (all 2,138 speakers)
d = M[SAA].copy()
d["non_native"] = (d.native_language != "english").astype(float)
flags = {}
for name in ["v1", "v2"]:
    for pol in ["A", "B"]:
        flags[(name, pol)] = (scores[name][SAA] >= thr[name][pol]).astype(float)
for pol in ["A", "B"]:
    flags[("v3", pol)] = flag_v3[pol][SAA]
oof = {"v1": scores["v1"][SAA], "v2": scores["v2"][SAA], "v3": s_v3_oof[SAA]}

import statsmodels.api as sm

fair, lang_rows = {}, []
big = d.native_language.value_counts()
langs = big[big >= 25].index
for (name, pol), fl in flags.items():
    dd = d.assign(flagged=fl)
    res = {"overall_fpr": dd.flagged.mean() * 100}
    for grp, g in [("native", dd[dd.non_native == 0]), ("non_native", dd[dd.non_native == 1])]:
        res[grp] = {"n": int(len(g)), "fpr": g.flagged.mean() * 100,
                    "ci95": bootstrap_ci(lambda a, b: b.mean() * 100, np.zeros(len(g)), g.flagged.values,
                                         n_boot=NBOOT)}
    res["gap"] = res["non_native"]["fpr"] - res["native"]["fpr"]
    res["ratio"] = res["non_native"]["fpr"] / res["native"]["fpr"] if res["native"]["fpr"] else None
    res["by_gender"] = dd.groupby("gender").flagged.mean().mul(100).to_dict()
    for lg in langs:
        g = dd[dd.native_language == lg]
        lang_rows.append({"model": name, "policy": pol, "language": lg, "n": len(g), "fpr": g.flagged.mean() * 100})
    try:
        dl = dd[dd.gender.isin(["F", "M"])]
        if 0 < dl.flagged.sum() < len(dl):
            z = lambda c: (dl[c] - dl[c].mean()) / (dl[c].std() + 1e-9)
            Xl = pd.DataFrame({"non_native": dl.non_native, "snr_z": z("est_snr_db"), "rolloff_z": z("rolloff99_hz"),
                               "duration_z": z("duration_s"), "male": (dl.gender == "M").astype(float)})
            ft = sm.Logit(dl.flagged.values, sm.add_constant(Xl)).fit(disp=0)
            ci = ft.conf_int().loc["non_native"].values
            res["logit_non_native_or"] = {"or": float(np.exp(ft.params["non_native"])),
                                          "ci95": [float(np.exp(ci[0])), float(np.exp(ci[1]))],
                                          "p": float(ft.pvalues["non_native"]), "n": int(len(dl))}
    except Exception:
        res["logit_error"] = traceback.format_exc()[-500:]
    fair.setdefault(name, {})[pol] = res
# threshold-free: how well does the score separate non-native from native real speakers? 0.5 = no accent effect
for name, s in oof.items():
    fair[name]["accent_auc_threshold_free"] = float(roc_auc_score(d.non_native.values, s))
    # same operating point for every model: threshold giving 5% false alarms on all SAA speakers together
    t5 = np.quantile(s, 0.95)
    fl = s >= t5
    fair[name]["at_5pct_overall_saa_fpr"] = {"native": float(fl[d.non_native.values == 0].mean() * 100),
                                             "non_native": float(fl[d.non_native.values == 1].mean() * 100)}
R["fairness"] = fair
pd.DataFrame(lang_rows).to_csv(os.path.join(OUT_DIR, "e4b_saa_by_language.csv"), index=False)
d[["utt_id", "speaker", "native_language", "gender"]].assign(fold=fold[SAA], score_v1=oof["v1"], score_v2=oof["v2"],
                                                            score_v3_oof=oof["v3"]).to_csv(
    os.path.join(OUT_DIR, "scores_saa_oof.csv.gz"), index=False, compression="gzip")
save_json("k6_report.json", R)

# ---------------------------------------------------------------- export the fold-0 v3 model
import joblib

mdir = os.path.join(OUT_DIR, "model_v3")
os.makedirs(mdir, exist_ok=True)
joblib.dump(clf_v3_f0, os.path.join(mdir, "model.joblib"))
json.dump({"model_name": "voiceguard-detector", "version": "v3-accent-candidate",
           "encoder": "facebook/wav2vec2-base", "layer": LAYER, "pooling": "mean over time",
           "preprocess_version": M.preprocess_version.iloc[0],
           "classifier": "StandardScaler + LogisticRegression(C=0.1, class_weight=balanced)",
           "score_convention": "decision_function; higher = fake",
           "thresholds": {"policy_A_1pct_fpr_on_asv_calib": thr_v3_f0["A"],
                          "policy_B_strictest_of_asv_and_lib_calib": thr_v3_f0["B"]},
           "trained_on": f"v2 data ({len(base_idx)}) + {n_add_f0} Speech Accent Archive speakers (80%, fold0 held out)",
           "held_out_saa_fold": FOLDS[0], "sklearn_version": _sk.__version__},
          open(os.path.join(mdir, "config.json"), "w"), indent=1)
R["runtime_min"] = round((time.time() - T0) / 60, 1)
save_json("k6_report.json", R)
log("DONE")
