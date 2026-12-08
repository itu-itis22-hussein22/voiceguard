"""K4 — E2 (RQ2): label-free drift detection on simulated production streams.

Model: model_v1 exported by K3 (same model the service will run).
Real traffic: drift_ref (reference window only) and drift_live (streams only): no recording is in both,
and recordings are drawn without replacement inside a stream.
"""
import joblib
import numpy as np
import pandas as pd

from voiceguard.drift import (SIGNALS, STAT_COLUMNS, ReferenceModel, alarm_events, calibrate_thresholds,
                              window_signals)
from voiceguard.splits import _stable_rank

# 2,000 requests: the live real pool (drift_live, ~2,200 recordings) must cover one stream without repeats
STREAM_LEN, CHANGE_AT, REF_N, KNOWN_FAKE = 2000, 800, 1000, 0.05
WINDOWS = [200, 400]
N_CAL, N_TEST = (3, 2) if DRY_RUN else (20, 20)
R = {"dry_run": DRY_RUN, "stream_len": STREAM_LEN, "change_at": CHANGE_AT, "windows": WINDOWS}

cfg = json.load(open(find_inputs("config.json")[0]))
L = int(cfg["layer"])
thr_a = float(cfg["thresholds"]["policy_A_1pct_fpr_on_asv_calib"])
clf = joblib.load(find_inputs("model.joblib")[0])

metas, embs = [], []
for part in ["asv", "other"]:
    metas.append(pd.read_csv(find_inputs(f"meta_{part}.csv")[0], low_memory=False))
    embs.append(np.load(find_inputs(f"emb_{part}_L{L}.npy")[0]))
M = pd.concat(metas, ignore_index=True)
E = np.vstack(embs)
keep = M["ok"].astype(str).str.lower().eq("true").values
M, E = M[keep].reset_index(drop=True), E[keep].astype(np.float32)
M["generator"] = M["generator"].fillna("").astype(str) if "generator" in M else ""
M["voice_seen"] = M["voice_seen"].astype(str).str.lower().eq("true") if "voice_seen" in M else False
S = clf.decision_function(E)
ST = M[STAT_COLUMNS].to_numpy(dtype=float)
log("loaded", len(M))


def pool(mask):
    return np.where(mask)[0]


known = pool(M.split.isin(["asv_calib", "asv_val"]).values & (M.label.values == 1))
known_rank = _stable_rank(M.utt_id.values[known])
half = np.median(known_rank)
POOLS = {
    "ref_real": pool(M.split.eq("drift_ref").values),
    "live_real": pool(M.split.eq("drift_live").values),
    "known_ref": known[known_rank <= half],
    "known_live": known[known_rank > half],
    "benign_itw": pool(M.split.eq("itw_stream").values & (M.label.values == 0)),
    "benign_saa": pool(M.split.eq("saa_val").values),
    "attack_piper": pool(M.split.eq("lib_ref").values & M.generator.eq("piper").values & M.voice_seen.values),
    "attack_kokoro": pool(M.split.eq("lib_ref").values & M.generator.eq("kokoro").values & M.voice_seen.values),
}
R["pool_sizes"] = {k: int(len(v)) for k, v in POOLS.items()}
R["sampling_with_replacement"] = []
log("pools", R["pool_sizes"])


def draw(rng, name, n):
    p = POOLS[name]
    if len(p) >= n:
        return rng.choice(p, n, replace=False)
    R["sampling_with_replacement"].append(name)   # only expected in DRY_RUN
    return rng.choice(p, n, replace=True)


# reference window
rng0 = np.random.default_rng(12345)
n_kf = int(REF_N * KNOWN_FAKE)
ref_idx = np.r_[draw(rng0, "ref_real", REF_N - n_kf), draw(rng0, "known_ref", n_kf)]
ref = ReferenceModel(E[ref_idx], S[ref_idx], ST[ref_idx], threshold=thr_a, seed=0)
R["reference_pred_fake_rate"] = ref.pred_fake_rate


def stream(scenario, seed):
    rng = np.random.default_rng(seed)
    n_post = STREAM_LEN - CHANGE_AT
    kf_pre, kf_post = int(CHANGE_AT * KNOWN_FAKE), int(n_post * KNOWN_FAKE)
    real_pre_n, real_post_n = CHANGE_AT - kf_pre, n_post - kf_post
    extra, extra_n = None, 0
    if scenario.startswith("benign_"):                 # pool name == scenario name
        extra, extra_n = scenario, real_post_n // 2       # half of the real traffic comes from the new population
    elif scenario.startswith("attack"):
        gen, pct = scenario.split("_")[1], int(scenario.split("_")[2])
        extra, extra_n = f"attack_{gen}", int(round(n_post * pct / 100))
    live = draw(rng, "live_real", real_pre_n + real_post_n - extra_n)
    kf = draw(rng, "known_live", kf_pre + kf_post)
    pre = np.r_[live[:real_pre_n], kf[:kf_pre]]
    post = np.r_[live[real_pre_n:], kf[kf_pre:]]
    if extra:
        post = np.r_[post, draw(rng, extra, extra_n)]
    rng.shuffle(pre)
    rng.shuffle(post)
    idx = np.r_[pre, post]
    assert len(idx) == STREAM_LEN
    return idx


SCENARIOS = ["none", "benign_itw", "benign_saa"] + [f"attack_{g}_{p}" for g in ["piper", "kokoro"] for p in [5, 10, 25]]
win_rows, alarm_rows = [], []

# calibration on no-drift streams (seeds 1000+)
cal_windows = {W: [] for W in WINDOWS}
for i in range(N_CAL):
    idx = stream("none", 1000 + i)
    for W in WINDOWS:
        cal_windows[W] += window_signals(ref, E[idx], S[idx], ST[idx], W, seed=1000 + i)
THR = {W: calibrate_thresholds(cal_windows[W], 0.99) for W in WINDOWS}
R["alarm_thresholds"] = THR
log("calibrated", THR)

for sc in SCENARIOS:
    for seed in range(N_TEST):
        idx = stream(sc, seed)
        frac_fake_post = float((M.label.values[idx[CHANGE_AT:]] == 1).mean())
        for W in WINDOWS:
            ws = window_signals(ref, E[idx], S[idx], ST[idx], W, seed=seed)
            for w in ws:
                win_rows.append({"scenario": sc, "seed": seed, "W": W, **w})
            for sig in SIGNALS:
                pre = [w for w in ws if w["end"] <= CHANGE_AT]
                pre_alarms = alarm_events(pre, sig, THR[W][sig], consecutive=2)
                # detection is measured on post-change windows only, with a fresh counter, so an earlier
                # false alarm cannot hide a later detection; minimum possible delay = 2 * W
                post_alarms = alarm_events(ws, sig, THR[W][sig], consecutive=2, start_after=CHANGE_AT)
                all_alarms = alarm_events(ws, sig, THR[W][sig], consecutive=2)
                alarm_rows.append({"scenario": sc, "seed": seed, "W": W, "signal": sig,
                                   "pre_change_alarms": len(pre_alarms),
                                   "alarms_total": len(all_alarms),
                                   "detected": len(post_alarms) > 0,
                                   "delay": (post_alarms[0] - CHANGE_AT) if post_alarms else None,
                                   "fake_share_post": frac_fake_post})
    pd.DataFrame(alarm_rows).to_csv(os.path.join(OUT_DIR, "e2_alarms.csv"), index=False)
    log("scenario", sc, "done")
pd.DataFrame(win_rows).to_csv(os.path.join(OUT_DIR, "e2_window_signals.csv"), index=False)

A = pd.DataFrame(alarm_rows)
A["any_pre_change_alarm"] = A.pre_change_alarms > 0
summary = (A.groupby(["scenario", "W", "signal"])
           .agg(streams=("seed", "size"),
                pre_change_false_alarm_rate=("any_pre_change_alarm", "mean"),
                pre_change_alarms_per_10k=("pre_change_alarms", lambda v: v.sum() / (len(v) * CHANGE_AT) * 1e4),
                alarms_per_10k_whole_stream=("alarms_total", lambda v: v.sum() / (len(v) * STREAM_LEN) * 1e4),
                detection_rate=("detected", "mean"), median_delay=("delay", "median"))
           .reset_index())
# for the no-drift scenario every alarm is false: alarms_per_10k_whole_stream is the false-alarm rate
summary.to_csv(os.path.join(OUT_DIR, "e2_summary.csv"), index=False)
R["E2_summary"] = summary.round(3).to_dict(orient="records")
R["sampling_with_replacement"] = sorted(set(R["sampling_with_replacement"]))
if R["sampling_with_replacement"] and not DRY_RUN:
    R["WARNING"] = ("some pools were too small and were sampled with replacement: "
                    + ", ".join(R["sampling_with_replacement"]) + " — repeated recordings inside a stream")
R["runtime_min"] = round((time.time() - T0) / 60, 1)
save_json("k4_report.json", R)
log("DONE")
