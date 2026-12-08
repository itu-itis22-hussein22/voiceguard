"""K3 — E1 (RQ1), E3 (RQ3), E4 (fairness) and export of model_v1.

Inputs: K2 outputs (meta_asv.csv, meta_other.csv, emb_*_L*.npy, aasist_other.csv),
        feasibility F1 output (aasist_scores.csv: full ASVspoof/ITW AASIST scores),
        ASVspoof 2019 LA dataset (official ASV scores for min t-DCF).
Rule: test splits (asv_eval, itw_test, lib_test, saa_test) are only evaluated, never used for choices.
Score convention: higher = fake.
"""
import subprocess
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from voiceguard.metrics import bootstrap_ci, eer, rates_at_threshold, threshold_at_fpr, tpr_at_fpr

LAYERS = [2, 4, 6, 9, 12]
TARGET_FPR = 0.01
NBOOT = 30 if DRY_RUN else 1000
KS = [0, 5, 10] if DRY_RUN else [0, 10, 50, 150, 500]   # k=0 reproduces v1
SEEDS = [0] if DRY_RUN else [0, 1, 2, 3, 4]
POISON_K = 10 if DRY_RUN else 150
POISON_FRACS = [0.3, 0.6]
GENS = ["piper", "kokoro"]
import sklearn as _sk
R = {"dry_run": DRY_RUN, "target_fpr": TARGET_FPR,
     "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": _sk.__version__}}

# ---------------------------------------------------------------- load
metas, embs = [], {L: [] for L in LAYERS}
for part in ["asv", "other"]:
    metas.append(pd.read_csv(find_inputs(f"meta_{part}.csv")[0], low_memory=False))
    for L in LAYERS:
        embs[L].append(np.load(find_inputs(f"emb_{part}_L{L}.npy")[0]))
M = pd.concat(metas, ignore_index=True)
E16 = {L: np.vstack(embs[L]) for L in LAYERS}
assert all(len(E16[L]) == len(M) for L in LAYERS), "meta/embedding row mismatch"
keep = M["ok"].astype(str).str.lower().eq("true").values
M, E16 = M[keep].reset_index(drop=True), {L: E16[L][keep] for L in LAYERS}
for c in ["generator", "voice", "native_language", "gender", "attack"]:
    M[c] = M[c].fillna("").astype(str) if c in M else ""
M["voice_seen"] = M["voice_seen"].astype(str).str.lower().eq("true") if "voice_seen" in M else False
M["speaker"] = M["speaker"].astype(str)
y = M.label.astype(int).values
spk = M.speaker.values
R["n_rows"] = int(len(M))
R["rows_by_split"] = M.groupby("split").size().to_dict()
log("loaded", len(M), "rows")


def X(L, idx=None):
    e = E16[L] if idx is None else E16[L][idx]
    return e.astype(np.float32)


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
    a = sel(split="asv_calib")
    lc = sel(split="lib_calib")
    thr_a = threshold_at_fpr(y[a], s[a], TARGET_FPR)
    thr_lib = threshold_at_fpr(y[lc], s[lc], TARGET_FPR)
    return {"A": thr_a, "lib_calib": thr_lib, "B": max(thr_a, thr_lib)}


LIB_TEST_REAL = sel(split="lib_test", label=0)


def tts_set(split, gen, seen):
    return sel(split=split, label=1, generator=gen) & (M.voice_seen.values == seen)


TEST_SETS = {
    "asv_eval": sel(split="asv_eval"),
    "itw_test": sel(split="itw_test"),
    "lib_test_piper_seen": LIB_TEST_REAL | tts_set("lib_test", "piper", True),
    "lib_test_piper_unseen": LIB_TEST_REAL | tts_set("lib_test", "piper", False),
    "lib_test_kokoro_seen": LIB_TEST_REAL | tts_set("lib_test", "kokoro", True),
    "lib_test_kokoro_unseen": LIB_TEST_REAL | tts_set("lib_test", "kokoro", False),
}


def evaluate(s, m, thr, ci=False):
    m = m & ~np.isnan(s)
    yy, ss = y[m], s[m]
    out = {"n_real": int((yy == 0).sum()), "n_fake": int((yy == 1).sum())}
    if out["n_real"] and out["n_fake"]:
        out["eer"] = eer(yy, ss)[0]
        out["tpr_at_1fpr_oracle"] = tpr_at_fpr(yy, ss, TARGET_FPR)
        if ci:
            out["eer_ci95"] = bootstrap_ci(lambda a, b: eer(a, b)[0], yy, ss, n_boot=NBOOT, groups=spk[m])
            out["tpr_at_1fpr_oracle_ci95"] = bootstrap_ci(lambda a, b: tpr_at_fpr(a, b, TARGET_FPR), yy, ss,
                                                          n_boot=NBOOT, groups=spk[m])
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


# ---------------------------------------------------------------- E1: layer choice (asv_calib only) + v1
tr = sel(split="asv_train")
cal = sel(split="asv_calib")
layer_rows = []
for L in LAYERS:
    clf = fit(X(L, tr), y[tr])
    s = clf.decision_function(X(L))
    row = {"layer": L, "asv_calib_eer": eer(y[cal], s[cal])[0]}
    for name, m in TEST_SETS.items():
        mm = m & ~np.isnan(s)
        if len(np.unique(y[mm])) == 2:
            row[f"{name}_eer"] = eer(y[mm], s[mm])[0]
    layer_rows.append(row)
    log("layer", row)
pd.DataFrame(layer_rows).to_csv(os.path.join(OUT_DIR, "e1_layer_ablation.csv"), index=False)
BEST = int(min(layer_rows, key=lambda r: r["asv_calib_eer"])["layer"])
R["layer_chosen_on_asv_calib"] = BEST
clf_v1 = fit(X(BEST, tr), y[tr])
s_v1 = clf_v1.decision_function(X(BEST))
thr_v1 = thresholds(s_v1)
R["v1_thresholds"] = thr_v1
R["E1"] = {"v1": {n: evaluate(s_v1, m, thr_v1, ci=True) for n, m in TEST_SETS.items()}}
save_json("k3_report.json", R)

# Shortcut ablation for OUR model (RQ1): same layer, same classifier, embeddings of the unprocessed audio
R["E1_shortcut_ablation"] = {}
for L in [2, 4]:
    try:
        raw = np.vstack([np.load(find_inputs(f"embraw_{p}_L{L}.npy")[0]) for p in ["asv", "other"]])[keep]
        clf_raw = fit(raw[tr].astype(np.float32), y[tr])
        s_raw = clf_raw.decision_function(raw.astype(np.float32))
        clf_can = fit(X(L, tr), y[tr])
        s_can = clf_can.decision_function(X(L))
        res = {}
        for name, s_ in [("raw", s_raw), ("canonical", s_can)]:
            thr_ = thresholds(s_)
            res[name] = {"asv_calib_eer": eer(y[cal], s_[cal])[0],
                         **{n: evaluate(s_, m, thr_, ci=True) for n, m in TEST_SETS.items()}}
        R["E1_shortcut_ablation"][f"layer{L}"] = res
    except Exception:
        R["E1_shortcut_ablation"][f"layer{L}"] = {"error": traceback.format_exc()[-800:]}
save_json("k3_report.json", R)

# AASIST baselines: ASVspoof/ITW from the feasibility run, LibriSpeech/TTS from K2b
R["E1_aasist_errors"] = {}
try:
    f1 = pd.read_csv(find_inputs("aasist_scores.csv")[0])
except Exception:
    f1 = None
    R["E1_aasist_errors"]["load_f1"] = traceback.format_exc()[-800:]
try:
    other = pd.read_csv(find_inputs("aasist_other.csv")[0])
except Exception:
    other = pd.DataFrame({"utt_id": [], "aasist_bona_score": []})
    R["E1_aasist_errors"]["load_other"] = traceback.format_exc()[-800:]
for model_col in (["AASIST_raw", "AASIST-L_raw", "AASIST_trim"] if f1 is not None else []):
  try:
        fake_score = pd.concat([pd.Series(-f1[model_col].values, index=f1["utt"].astype(str)),
                                pd.Series(-other["aasist_bona_score"].values, index=other["utt_id"].astype(str))
                                if model_col == "AASIST_raw" else pd.Series(dtype=float)])
        fake_score = fake_score[~fake_score.index.duplicated()]
        s_a = M.utt_id.astype(str).map(fake_score).astype(float).values
        thr_a = {"A": threshold_at_fpr(y[cal & ~np.isnan(s_a)], s_a[cal & ~np.isnan(s_a)], TARGET_FPR)}
        lc = sel(split="lib_calib") & ~np.isnan(s_a)
        thr_a["B"] = max(thr_a["A"], threshold_at_fpr(y[lc], s_a[lc], TARGET_FPR)) if lc.sum() and \
            len(np.unique(y[lc])) == 2 else thr_a["A"]
        R["E1"][model_col] = {n: evaluate(s_a, m, thr_a, ci=True) for n, m in TEST_SETS.items()
                              if (m & ~np.isnan(s_a)).sum() > 0}
        if model_col == "AASIST_raw":
            s_aasist = s_a
  except Exception:
    R["E1_aasist_errors"][model_col] = traceback.format_exc()[-800:]
save_json("k3_report.json", R)

# min t-DCF on asv_eval (official tool from the AASIST repo; np.float removed in numpy>=1.24)
try:
    if not os.path.isdir("/tmp/aasist/models"):
        subprocess.run("git clone -q https://github.com/clovaai/aasist /tmp/aasist", shell=True, check=True)
    sys.path.insert(0, "/tmp/aasist")
    np.float = float
    from evaluation import calculate_tDCF_EER
    asv_scores = find_inputs("ASVspoof2019.LA.asv.eval.gi.trl.scores.txt")[0]
    ev = sel(split="asv_eval")
    tdcf = {}
    for name, s in [("v1", s_v1)] + ([("AASIST_raw", s_aasist)] if "s_aasist" in dir() else []):
      try:
        m = ev & ~np.isnan(s)
        fn = f"/tmp/cm_{name}.txt"
        with open(fn, "w") as f:
            for utt, att, lab, sc in zip(M.utt_id[m], M.attack[m], y[m], s[m]):
                f.write(f"{utt} {att if lab else '-'} {'spoof' if lab else 'bonafide'} {-sc}\n")  # tool: higher = real
        e, t = calculate_tDCF_EER(fn, asv_scores, f"/tmp/tdcf_{name}.txt")
        tdcf[name] = {"eer": float(e), "min_tdcf": float(t)}
      except Exception:
        tdcf[name] = {"error": traceback.format_exc()[-800:]}
    R["E1_min_tdcf_asv_eval"] = tdcf
except Exception:
    R["E1_tdcf_error"] = traceback.format_exc()[-1500:]
save_json("k3_report.json", R)
# per-file scores (for ROC/DET curves, score histograms and any metric computed later without re-running)
cols = [c for c in ["utt_id", "source", "split", "label", "speaker", "gender", "native_language", "generator",
                    "voice", "voice_seen", "attack"] + [c for c in ["duration_s", "silence_ratio", "rms_dbfs",
                    "rolloff99_hz", "est_snr_db"] if c in M] if c in M]
scores_df = M[cols].copy()
scores_df["score_v1"] = s_v1
if "s_aasist" in dir():
    scores_df["score_aasist"] = s_aasist
scores_df.to_csv(os.path.join(OUT_DIR, "scores_per_file.csv.gz"), index=False, compression="gzip")
R["score_files"] = {"scores_per_file.csv.gz": "higher = fake; thresholds in v1_thresholds"}
log("E1 done")

# ---------------------------------------------------------------- export model_v1 (+ MLflow)
import joblib
import sklearn

mdir = os.path.join(OUT_DIR, "model_v1")
os.makedirs(mdir, exist_ok=True)
joblib.dump(clf_v1, os.path.join(mdir, "model.joblib"))
config = {
    "model_name": "voiceguard-detector", "version": "v1",
    "encoder": "facebook/wav2vec2-base", "layer": BEST, "pooling": "mean over time",
    "input_normalization": "per-clip zero mean, unit variance (after canonical preprocessing)",
    "preprocess_version": M.preprocess_version.iloc[0],
    "classifier": "StandardScaler + LogisticRegression(C=0.1, class_weight=balanced)",
    "score_convention": "decision_function; higher = fake (not a calibrated probability)",
    "thresholds": {"policy_A_1pct_fpr_on_asv_calib": thr_v1["A"], "policy_B_strictest_of_asv_and_lib_calib": thr_v1["B"]},
    "trained_on": f"ASVspoof 2019 LA train ({int(tr.sum())} files)",
    "sklearn_version": sklearn.__version__,
}
json.dump(config, open(os.path.join(mdir, "config.json"), "w"), indent=1)
json.dump(R["E1"]["v1"], open(os.path.join(mdir, "metrics.json"), "w"), indent=1, default=float)
try:
    if not os.environ.get("VG_SKIP_PIP"):
        subprocess.run(f"{sys.executable} -m pip install -q mlflow", shell=True, check=False)
    import mlflow
    # recent MLflow versions refuse the plain file store; use a SQLite DB + local artifact folder
    mlflow.set_tracking_uri("sqlite:///" + os.path.join(OUT_DIR, "mlflow.db"))
    _exp = mlflow.get_experiment_by_name("voiceguard-interim")
    MLFLOW_EXP = _exp.experiment_id if _exp else mlflow.create_experiment(
        "voiceguard-interim", artifact_location="file:" + os.path.join(OUT_DIR, "mlartifacts"))
    with mlflow.start_run(experiment_id=MLFLOW_EXP, run_name="v1"):
        mlflow.log_params({"layer": BEST, "C": 0.1, "train": "asv_train"})
        for n, r in R["E1"]["v1"].items():
            if "eer" in r:
                mlflow.log_metric(f"{n}_eer", r["eer"])
        mlflow.log_artifacts(mdir, artifact_path="model_v1")
        mlflow.set_tag("role", "v1 (champion)")
    R["mlflow"] = "ok"
except Exception:
    R["mlflow"] = traceback.format_exc()[-800:]
save_json("k3_report.json", R)

# ---------------------------------------------------------------- E3: adaptation + acceptance rules
Xtr = X(BEST, tr)
ytr = y[tr]
X_all = X(BEST)
pool_fake = {g: np.where(tts_set("lib_adapt", g, True))[0] for g in GENS}
pool_real = np.where(sel(split="lib_adapt", label=0))[0]
val_v1 = val_metrics(s_v1, thr_v1)
R["E3_v1_validation"] = val_v1
rows = []
scores_for_e4 = {}


def run_adapt(gen, k, seed, flip=0.0):
    rng = np.random.default_rng(seed * 1000 + k)
    f_idx = rng.choice(pool_fake[gen], min(k, len(pool_fake[gen])), replace=False)
    r_idx = rng.choice(pool_real, min(k, len(pool_real)), replace=False)
    f_lab = np.ones(len(f_idx), int)
    if flip:
        f_lab[rng.choice(len(f_idx), int(round(flip * len(f_idx))), replace=False)] = 0  # fakes reported as real
    clf = fit(np.vstack([Xtr, X_all[f_idx], X_all[r_idx]]), np.r_[ytr, f_lab, np.zeros(len(r_idx), int)])
    s = clf.decision_function(X_all)
    thr = thresholds(s)
    row = {"generator": gen, "k": k, "seed": seed, "flip": flip, "thr_A": thr["A"], "thr_B": thr["B"],
           "n_fake_used": len(f_idx), "n_real_used": len(r_idx), "n_fake_labeled_real": int((f_lab == 0).sum())}
    for n, m in TEST_SETS.items():
        r = evaluate(s, m, thr)
        row[f"{n}_eer"] = r.get("eer")
        for pol in ["A", "B"]:
            row[f"{n}_{pol}_fpr"] = r[pol]["fpr"]
            row[f"{n}_{pol}_tpr"] = r[pol]["tpr"]
    for pol in ["A", "B"]:
        row[f"saa_test_gap_{pol}"] = saa_gap(s, thr[pol], "saa_test")
    v = val_metrics(s, thr)
    row.update({f"val_{a}": b for a, b in v.items()})
    row["R1"] = v[f"lib_val_{gen}_tpr_B"] - val_v1[f"lib_val_{gen}_tpr_B"] >= 10
    row["R2"] = v["asv_val_eer"] - val_v1["asv_val_eer"] <= 1.0
    row["R3"] = v["lib_val_real_fpr_B"] <= 2.0
    row["R4"] = v["saa_val_gap_B"] - val_v1["saa_val_gap_B"] <= 5.0
    row["accepted"] = bool(row["R1"] and row["R2"] and row["R3"] and row["R4"])
    return row, s, thr


for gen in GENS:
    for k in KS:
        for seed in (SEEDS if k > 0 else [0]):        # k=0 is deterministic (= v1)
            row, s, thr = run_adapt(gen, k, seed)
            rows.append(row)
            if gen == "piper" and k == KS[-2 if len(KS) > 1 else 0] and seed == 0:
                scores_for_e4[f"adapted_piper_k{k}"] = (s, thr)
                pd.DataFrame({"utt_id": M.utt_id, f"score_adapted_piper_k{k}": s}).to_csv(
                    os.path.join(OUT_DIR, f"scores_adapted_piper_k{k}.csv.gz"), index=False, compression="gzip")
            log("E3", gen, k, seed, "accepted", row["accepted"])
            pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "e3_adaptation_runs.csv"), index=False)
    for flip in POISON_FRACS:
        for seed in SEEDS:
            row, _, _ = run_adapt(gen, POISON_K, seed, flip=flip)
            row["poisoned"] = True
            rows.append(row)
            log("E3 poison", gen, flip, seed, "accepted", row["accepted"])
            pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "e3_adaptation_runs.csv"), index=False)
D = pd.DataFrame(rows)
D["poisoned"] = D.get("poisoned", False)
D["poisoned"] = D["poisoned"].fillna(False).astype(bool)
for c in ["R1", "R2", "R3", "R4", "accepted"]:
    D[c] = D[c].astype(float)                       # booleans -> rates in the summary
num = D.select_dtypes("number").columns.difference(["k", "seed", "flip", "R1", "R2", "R3", "R4", "accepted"])
G = D.groupby(["poisoned", "generator", "k", "flip"])[list(num) + ["R1", "R2", "R3", "R4", "accepted"]].agg(["mean", "std"]).round(3)
G.columns = [f"{a}_{b}" for a, b in G.columns]          # flatten (metric, stat) for JSON/CSV
G = G.reset_index()
G.to_csv(os.path.join(OUT_DIR, "e3_summary.csv"), index=False)
R["E3_summary"] = G.to_dict(orient="records")
save_json("k3_report.json", R)
try:  # one MLflow run per adaptation run (evidence of experiment tracking)
    if R.get("mlflow") == "ok":
        for row in D.to_dict(orient="records"):
            name = f"adapt_{row['generator']}_k{row['k']}_seed{row['seed']}" + (f"_poison{row['flip']}" if row["poisoned"] else "")
            with mlflow.start_run(experiment_id=MLFLOW_EXP, run_name=name):
                mlflow.log_params({k: row[k] for k in ["generator", "k", "seed", "flip", "poisoned", "n_fake_used", "n_real_used"]})
                mlflow.log_metrics({k: float(v) for k, v in row.items()
                                    if isinstance(v, (int, float, np.floating, bool)) and k not in
                                    ("k", "seed", "flip") and v == v})
                mlflow.set_tag("role", "challenger candidate")
        R["mlflow_e3_runs"] = int(len(D))
except Exception:
    R["mlflow_e3_error"] = traceback.format_exc()[-800:]
save_json("k3_report.json", R)
log("E3 done")

# ---------------------------------------------------------------- E4: fairness
import statsmodels.api as sm

e4 = {}
models = {"v1": (s_v1, thr_v1), **scores_for_e4}
st = sel(split="saa_test")
for name, (s, thr) in models.items():
    e4[name] = {}
    for pol in ["A", "B"]:
        try:
            flagged = (s[st] >= thr[pol]).astype(float)
            d = M[st].assign(flagged=flagged)
            d["non_native"] = (d.native_language != "english").astype(float)
            res = {"overall_fpr": flagged.mean() * 100, "n": int(len(d))}
            for grp, g in [("native", d[d.non_native == 0]), ("non_native", d[d.non_native == 1])]:
                res[grp] = {"n": len(g), "fpr": g.flagged.mean() * 100,
                            "ci95": bootstrap_ci(lambda a, b: b.mean() * 100, np.zeros(len(g)), g.flagged.values,
                                                 n_boot=NBOOT)}
            res["gap_non_native_minus_native"] = res["non_native"]["fpr"] - res["native"]["fpr"]
            res["by_gender"] = d.groupby("gender").flagged.agg(["size", "mean"]).assign(
                mean=lambda t: t["mean"] * 100).to_dict(orient="index")
            big = d.native_language.value_counts()
            res["by_language_n25"] = (d[d.native_language.isin(big[big >= 25].index)]
                                      .groupby("native_language").flagged.agg(["size", "mean"])
                                      .assign(mean=lambda t: t["mean"] * 100).sort_values("mean", ascending=False)
                                      .to_dict(orient="index"))
            e4[name][pol] = res
        except Exception:
            e4[name][pol] = {"error": traceback.format_exc()[-800:]}
            continue
        try:  # is the accent gap still there when recording quality is held fixed?
            dl = d[d.gender.isin(["F", "M"])]                     # rows without sex are dropped, not merged
            if 0 < dl.flagged.sum() < len(dl):
                z = lambda c: (dl[c] - dl[c].mean()) / (dl[c].std() + 1e-9)
                Xl = pd.DataFrame({"non_native": dl.non_native, "snr_z": z("est_snr_db"),
                                   "rolloff_z": z("rolloff99_hz"), "duration_z": z("duration_s"),
                                   "male": (dl.gender == "M").astype(float)})
                fitl = sm.Logit(dl.flagged.values, sm.add_constant(Xl)).fit(disp=0)
                ci = fitl.conf_int().loc["non_native"].values
                e4[name][pol]["logit_non_native_odds_ratio"] = {
                    "or": float(np.exp(fitl.params["non_native"])), "ci95": [float(np.exp(ci[0])), float(np.exp(ci[1]))],
                    "p": float(fitl.pvalues["non_native"]), "n": int(len(dl))}
            else:
                e4[name][pol]["logit_non_native_odds_ratio"] = "skipped: no variation in flagged"
        except Exception:
            e4[name][pol]["logit_error"] = traceback.format_exc()[-800:]
    try:
        lt = sel(split="lib_test", label=0)
        e4[name]["lib_test_real_fpr_by_gender"] = {
            pol: {g: float((s[lt & sel(gender=g)] >= thr[pol]).mean() * 100) for g in ["F", "M"]
                  if (lt & sel(gender=g)).sum()} for pol in ["A", "B"]}
        ev = sel(split="asv_eval")
        e4[name]["asv_eval_eer_by_gender"] = {g: eer(y[ev & sel(gender=g)], s[ev & sel(gender=g)])[0]
                                              for g in ["F", "M"] if len(np.unique(y[ev & sel(gender=g)])) == 2}
    except Exception:
        e4[name]["gender_error"] = traceback.format_exc()[-800:]
R["E4"] = e4
R["runtime_min"] = round((time.time() - T0) / 60, 1)
save_json("k3_report.json", R)
log("DONE")
