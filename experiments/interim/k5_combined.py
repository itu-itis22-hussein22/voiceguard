"""K5 — E3b: adaptation with Piper AND Kokoro together, and export of the candidate model_v2.

Same protocol as E3 in K3 (same layer, classifier, splits, thresholds, test sets, acceptance rules),
but each run adds k fakes of EACH generator (2k fakes) plus min(2k, pool) real LibriSpeech recordings
from lib_adapt. Rule R1 requires the +10-point TPR gain on lib_val for BOTH generators.

Inputs: K2 outputs (meta_asv.csv, meta_other.csv, emb_*_L4.npy).
Outputs: e3b_combined_runs.csv, e3b_combined_summary.csv, e3b_per_voice.csv, e3b_fairness.json,
         scores_v2.csv.gz, model_v2/ (model.joblib, config.json, metrics.json), mlflow.db, k5_report.json
Score convention: higher = fake. Test splits are only evaluated, never used for choices.
"""
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from voiceguard.metrics import bootstrap_ci, eer, rates_at_threshold, threshold_at_fpr, tpr_at_fpr

LAYER = 4                    # chosen on asv_calib in K3 (k3_report.json: layer_chosen_on_asv_calib)
TARGET_FPR = 0.01
NBOOT = 30 if DRY_RUN else 1000
KS = [0, 5, 10] if DRY_RUN else [0, 10, 50, 150, 500]       # fakes PER generator; 500 = whole pool
SEEDS = [0] if DRY_RUN else [0, 1, 2, 3, 4]
POISON_K = 10 if DRY_RUN else 150
POISON_FRACS = [0.3, 0.6]
GENS = ["piper", "kokoro"]
import sklearn as _sk
R = {"dry_run": DRY_RUN, "layer": LAYER, "target_fpr": TARGET_FPR,
     "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": _sk.__version__}}

# ---------------------------------------------------------------- load
metas, embs = [], []
for part in ["asv", "other"]:
    metas.append(pd.read_csv(find_inputs(f"meta_{part}.csv")[0], low_memory=False))
    embs.append(np.load(find_inputs(f"emb_{part}_L{LAYER}.npy")[0]))
M = pd.concat(metas, ignore_index=True)
E = np.vstack(embs)
assert len(E) == len(M), "meta/embedding row mismatch"
keep = M["ok"].astype(str).str.lower().eq("true").values
M, E = M[keep].reset_index(drop=True), E[keep].astype(np.float32)
for c in ["generator", "voice", "native_language", "gender", "attack"]:
    M[c] = M[c].fillna("").astype(str) if c in M else ""
M["voice_seen"] = M["voice_seen"].astype(str).str.lower().eq("true") if "voice_seen" in M else False
M["speaker"] = M["speaker"].astype(str)
y = M.label.astype(int).values
spk = M.speaker.values
R["n_rows"] = int(len(M))
log("loaded", len(M), "rows")


def sel(**kw):
    m = np.ones(len(M), bool)
    for k, v in kw.items():
        vals = v if isinstance(v, (list, tuple, set)) else [v]
        m &= M[k].isin(vals).values
    return m


def fit(Xtr, ytr):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    return clf.fit(Xtr, ytr)


def thresholds(s):
    a, lc = sel(split="asv_calib"), sel(split="lib_calib")
    thr_a = threshold_at_fpr(y[a], s[a], TARGET_FPR)
    thr_lib = threshold_at_fpr(y[lc], s[lc], TARGET_FPR)
    return {"A": thr_a, "lib_calib": thr_lib, "B": max(thr_a, thr_lib)}


def tts_set(split, gen, seen):
    return sel(split=split, label=1, generator=gen) & (M.voice_seen.values == seen)


LIB_TEST_REAL = sel(split="lib_test", label=0)
TEST_SETS = {
    "asv_eval": sel(split="asv_eval"),
    "itw_test": sel(split="itw_test"),
    "lib_test_piper_seen": LIB_TEST_REAL | tts_set("lib_test", "piper", True),
    "lib_test_piper_unseen": LIB_TEST_REAL | tts_set("lib_test", "piper", False),
    "lib_test_kokoro_seen": LIB_TEST_REAL | tts_set("lib_test", "kokoro", True),
    "lib_test_kokoro_unseen": LIB_TEST_REAL | tts_set("lib_test", "kokoro", False),
    "lib_test_all": sel(split="lib_test"),
}


def evaluate(s, m, thr, ci=False):
    yy, ss = y[m], s[m]
    out = {"n_real": int((yy == 0).sum()), "n_fake": int((yy == 1).sum())}
    if out["n_real"] and out["n_fake"]:
        out["eer"] = eer(yy, ss)[0]
        out["tpr_at_1fpr_oracle"] = tpr_at_fpr(yy, ss, TARGET_FPR)
        if ci:
            out["eer_ci95"] = bootstrap_ci(lambda a, b: eer(a, b)[0], yy, ss, n_boot=NBOOT, groups=spk[m])
    for pol in ["A", "B"]:
        out[pol] = rates_at_threshold(yy, ss, thr[pol])
        if ci:
            for key, n in [("fpr", out["n_real"]), ("tpr", out["n_fake"])]:
                if n:
                    out[pol][f"{key}_ci95"] = bootstrap_ci(
                        lambda a, b, t=thr[pol], k=key: rates_at_threshold(a, b, t)[k], yy, ss,
                        n_boot=NBOOT, groups=spk[m])
    return out


def saa_gap(s, thr, split):
    m = sel(split=split)
    flagged = s[m] >= thr
    native = M.native_language.values[m] == "english"
    return float(flagged[~native].mean() * 100 - flagged[native].mean() * 100)


def val_metrics(s, thr):
    out = {"asv_val_eer": eer(y[sel(split="asv_val")], s[sel(split="asv_val")])[0],
           "lib_val_real_fpr_B": rates_at_threshold(y[sel(split="lib_val", label=0)],
                                                    s[sel(split="lib_val", label=0)], thr["B"])["fpr"],
           "saa_val_gap_B": saa_gap(s, thr["B"], "saa_val")}
    for g in GENS:
        f = tts_set("lib_val", g, True)
        out[f"lib_val_{g}_tpr_B"] = rates_at_threshold(y[f], s[f], thr["B"])["tpr"]
    return out


# ---------------------------------------------------------------- v1 (reference)
tr = sel(split="asv_train")
Xtr, ytr = E[tr], y[tr]
clf_v1 = fit(Xtr, ytr)
s_v1 = clf_v1.decision_function(E)
thr_v1 = thresholds(s_v1)
val_v1 = val_metrics(s_v1, thr_v1)
R["v1_thresholds"] = thr_v1
R["v1_validation"] = val_v1
R["v1_test"] = {n: evaluate(s_v1, m, thr_v1) for n, m in TEST_SETS.items()}
log("v1", {n: round(r.get("eer", float("nan")), 2) for n, r in R["v1_test"].items()})
save_json("k5_report.json", R)

# ---------------------------------------------------------------- E3b: combined adaptation
pool_fake = {g: np.where(tts_set("lib_adapt", g, True))[0] for g in GENS}
pool_real = np.where(sel(split="lib_adapt", label=0))[0]
R["pools"] = {**{g: int(len(v)) for g, v in pool_fake.items()}, "real": int(len(pool_real))}


def run_combined(k, seed, flip=0.0):
    rng = np.random.default_rng(seed * 1000 + k + 7)
    f_idx = np.concatenate([rng.choice(pool_fake[g], min(k, len(pool_fake[g])), replace=False) for g in GENS])
    r_idx = rng.choice(pool_real, min(len(f_idx), len(pool_real)), replace=False)
    f_lab = np.ones(len(f_idx), int)
    if flip:
        f_lab[rng.choice(len(f_idx), int(round(flip * len(f_idx))), replace=False)] = 0
    clf = fit(np.vstack([Xtr, E[f_idx], E[r_idx]]), np.r_[ytr, f_lab, np.zeros(len(r_idx), int)])
    s = clf.decision_function(E)
    thr = thresholds(s)
    row = {"generator": "piper+kokoro", "k_per_generator": k, "seed": seed, "flip": flip,
           "poisoned": bool(flip), "thr_A": thr["A"], "thr_B": thr["B"], "n_fake_used": len(f_idx),
           "n_real_used": len(r_idx), "n_fake_labeled_real": int((f_lab == 0).sum())}
    for n, m in TEST_SETS.items():
        r = evaluate(s, m, thr)
        row[f"{n}_eer"] = r.get("eer")
        row[f"{n}_tpr_at_1fpr_oracle"] = r.get("tpr_at_1fpr_oracle")
        for pol in ["A", "B"]:
            row[f"{n}_{pol}_fpr"] = r[pol]["fpr"]
            row[f"{n}_{pol}_tpr"] = r[pol]["tpr"]
    for pol in ["A", "B"]:
        row[f"saa_test_gap_{pol}"] = saa_gap(s, thr[pol], "saa_test")
    v = val_metrics(s, thr)
    row.update({f"val_{a}": b for a, b in v.items()})
    row["R1"] = all(v[f"lib_val_{g}_tpr_B"] - val_v1[f"lib_val_{g}_tpr_B"] >= 10 for g in GENS)
    row["R2"] = v["asv_val_eer"] - val_v1["asv_val_eer"] <= 1.0
    row["R3"] = v["lib_val_real_fpr_B"] <= 2.0
    row["R4"] = v["saa_val_gap_B"] - val_v1["saa_val_gap_B"] <= 5.0
    row["accepted"] = bool(row["R1"] and row["R2"] and row["R3"] and row["R4"])
    return row, clf, s, thr


rows = []
for k in KS:
    for seed in (SEEDS if k > 0 else [0]):
        row, *_ = run_combined(k, seed)
        rows.append(row)
        log("E3b", k, seed, "lib_test_all EER", round(row["lib_test_all_eer"], 2), "accepted", row["accepted"])
for flip in POISON_FRACS:
    for seed in SEEDS:
        row, *_ = run_combined(POISON_K, seed, flip=flip)
        rows.append(row)
        log("E3b poison", flip, seed, "accepted", row["accepted"])
D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT_DIR, "e3b_combined_runs.csv"), index=False)
for c in ["R1", "R2", "R3", "R4", "accepted", "poisoned"]:
    D[c] = D[c].astype(float)
num = D.select_dtypes("number").columns.difference(["k_per_generator", "seed", "flip", "poisoned"])
G = D.groupby(["poisoned", "k_per_generator", "flip"])[list(num)].agg(["mean", "std"]).round(3)
G.columns = [f"{a}_{b}" for a, b in G.columns]
G = G.reset_index()
G.to_csv(os.path.join(OUT_DIR, "e3b_combined_summary.csv"), index=False)
R["E3b_summary"] = G.to_dict(orient="records")
save_json("k5_report.json", R)

# ---------------------------------------------------------------- candidate model_v2: whole adapt pool
row_v2, clf_v2, s_v2, thr_v2 = run_combined(KS[-1], 0)
R["v2_run"] = row_v2
R["v2_test"] = {n: evaluate(s_v2, m, thr_v2, ci=True) for n, m in TEST_SETS.items()}
R["v1_test_ci"] = {n: evaluate(s_v1, m, thr_v1, ci=True) for n, m in TEST_SETS.items()}
save_json("k5_report.json", R)

# per voice on lib_test (seen and unseen voices of both generators)
pv = []
for (g, v, seen), _ in M[sel(split="lib_test", label=1)].groupby(["generator", "voice", "voice_seen"]):
    m = LIB_TEST_REAL | (sel(split="lib_test", label=1, voice=v))
    for name, s, thr in [("v1", s_v1, thr_v1), ("v2", s_v2, thr_v2)]:
        r = evaluate(s, m, thr)
        pv.append({"model": name, "generator": g, "voice": v, "voice_seen": seen, "n_fake": r["n_fake"],
                   "eer": r.get("eer"), "tpr_at_1fpr_oracle": r.get("tpr_at_1fpr_oracle"),
                   "A_tpr": r["A"]["tpr"], "B_tpr": r["B"]["tpr"]})
pd.DataFrame(pv).to_csv(os.path.join(OUT_DIR, "e3b_per_voice.csv"), index=False)

# fairness of v2 (same analysis as E4, without the regression)
fair = {}
st = sel(split="saa_test")
for name, s, thr in [("v1", s_v1, thr_v1), ("v2", s_v2, thr_v2)]:
    fair[name] = {}
    for pol in ["A", "B"]:
        d = M[st].assign(flagged=(s[st] >= thr[pol]).astype(float))
        nat = d.native_language == "english"
        big = d.native_language.value_counts()
        fair[name][pol] = {
            "overall_fpr": d.flagged.mean() * 100, "native_fpr": d.flagged[nat].mean() * 100,
            "non_native_fpr": d.flagged[~nat].mean() * 100,
            "by_language_n25": d[d.native_language.isin(big[big >= 25].index)].groupby("native_language")
            .flagged.mean().mul(100).round(1).sort_values(ascending=False).to_dict()}
    lt = sel(split="lib_test", label=0)
    fair[name]["lib_test_real_fpr_by_gender"] = {pol: {g: float((s[lt & sel(gender=g)] >= thr[pol]).mean() * 100)
                                                       for g in ["F", "M"] if (lt & sel(gender=g)).sum()}
                                                 for pol in ["A", "B"]}
save_json("e3b_fairness.json", fair)

cols = [c for c in ["utt_id", "source", "split", "label", "speaker", "generator", "voice", "voice_seen"] if c in M]
M[cols].assign(score_v1=s_v1, score_v2=s_v2).to_csv(os.path.join(OUT_DIR, "scores_v2.csv.gz"), index=False,
                                                    compression="gzip")

import joblib

mdir = os.path.join(OUT_DIR, "model_v2")
os.makedirs(mdir, exist_ok=True)
joblib.dump(clf_v2, os.path.join(mdir, "model.joblib"))
json.dump({
    "model_name": "voiceguard-detector", "version": "v2-candidate",
    "encoder": "facebook/wav2vec2-base", "layer": LAYER, "pooling": "mean over time",
    "input_normalization": "per-clip zero mean, unit variance (after canonical preprocessing)",
    "preprocess_version": M.preprocess_version.iloc[0],
    "classifier": "StandardScaler + LogisticRegression(C=0.1, class_weight=balanced)",
    "score_convention": "decision_function; higher = fake (not a calibrated probability)",
    "thresholds": {"policy_A_1pct_fpr_on_asv_calib": thr_v2["A"],
                   "policy_B_strictest_of_asv_and_lib_calib": thr_v2["B"]},
    "trained_on": f"ASVspoof 2019 LA train ({int(tr.sum())}) + lib_adapt: {row_v2['n_fake_used']} fakes "
                  f"(Piper + Kokoro, seen voices) + {row_v2['n_real_used']} real LibriSpeech",
    "acceptance": {k: bool(row_v2[k]) for k in ["R1", "R2", "R3", "R4", "accepted"]},
    "sklearn_version": _sk.__version__,
}, open(os.path.join(mdir, "config.json"), "w"), indent=1)
json.dump(R["v2_test"], open(os.path.join(mdir, "metrics.json"), "w"), indent=1, default=float)

try:
    if not os.environ.get("VG_SKIP_PIP"):
        import subprocess
        subprocess.run(f"{sys.executable} -m pip install -q mlflow", shell=True, check=False)
    import mlflow
    mlflow.set_tracking_uri("sqlite:///" + os.path.join(OUT_DIR, "mlflow.db"))
    exp = mlflow.create_experiment("voiceguard-interim-combined",
                                   artifact_location="file:" + os.path.join(OUT_DIR, "mlartifacts"))
    for r in pd.DataFrame(rows).to_dict(orient="records"):
        name = f"adapt_both_k{r['k_per_generator']}_seed{r['seed']}" + (f"_poison{r['flip']}" if r["poisoned"] else "")
        with mlflow.start_run(experiment_id=exp, run_name=name):
            mlflow.log_params({k: r[k] for k in ["k_per_generator", "seed", "flip", "poisoned", "n_fake_used",
                                                 "n_real_used"]})
            mlflow.log_metrics({k: float(v) for k, v in r.items() if isinstance(v, (int, float, np.floating, bool))
                                and k not in ("k_per_generator", "seed", "flip") and v == v})
            mlflow.set_tag("role", "challenger candidate")
    with mlflow.start_run(experiment_id=exp, run_name="v2-candidate"):
        mlflow.log_artifacts(mdir, artifact_path="model_v2")
        mlflow.set_tag("role", "v2 candidate (needs human approval)")
    R["mlflow"] = "ok"
except Exception:
    R["mlflow"] = traceback.format_exc()[-800:]
R["runtime_min"] = round((time.time() - T0) / 60, 1)
save_json("k5_report.json", R)
log("DONE")
