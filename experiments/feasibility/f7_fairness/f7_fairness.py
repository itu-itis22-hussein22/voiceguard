"""F7: fairness pre-check. Are REAL speakers wrongly flagged as fake more often for some accents (native language) or sex?
Model = F6 v1 (wav2vec2-base layer 4, canonical preprocessing, LR trained on ASVspoof train, threshold from ASVspoof dev)."""
import os, glob, json, time
import numpy as np, pandas as pd, librosa, torch
from transformers import Wav2Vec2Model
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
T0 = time.time(); OUT = "/kaggle/working"
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
f6e = glob.glob("/kaggle/input/**/f6_embeddings_layers4_10.npy", recursive=True)[0]
f6i = glob.glob("/kaggle/input/**/f6_index.csv", recursive=True)[0]
f4m = glob.glob("/kaggle/input/**/audio/manifest.csv", recursive=True)[0]
SAA = os.path.dirname(glob.glob("/kaggle/input/**/speakers_all.csv", recursive=True)[0])
E = np.load(f6e)[:, 0, :].astype(np.float32); I = pd.read_csv(f6i)
y = (I.key == "bonafide").values
tr, dv = np.where(I.set == "asv_train")[0], np.where(I.set == "asv_dev")[0]
clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced")).fit(E[tr], y[tr])
def eer_thr(b, s):
    sc = np.concatenate([b, s]); yy = np.r_[np.ones(len(b)), np.zeros(len(s))]; o = np.argsort(sc); yy = yy[o]; sc = sc[o]
    frr = np.r_[0, np.cumsum(yy) / yy.sum()]; far = np.r_[1, 1 - np.cumsum(1 - yy) / (1 - yy).sum()]
    i = np.argmin(np.abs(frr - far)); return float((frr[i] + far[i]) / 2 * 100), float(sc[max(i - 1, 0)])
sd = clf.decision_function(E[dv]); dev_eer, THR = eer_thr(sd[y[dv]], sd[~y[dv]])
log("dev EER", dev_eer, "thr", THR)
res = {"model": "F6 v1: wav2vec2-base layer 4, canonical preprocessing, LR on ASVspoof train", "dev_EER": round(dev_eer, 2)}

def boot(flags, n=2000):
    r = np.random.default_rng(0); flags = np.asarray(flags, float)
    b = [flags[r.integers(0, len(flags), len(flags))].mean() for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)) * 100, 1), round(float(np.percentile(b, 97.5)) * 100, 1)]

# ---- (a) LibriSpeech real speakers by gender (from F4/F6, same sentences design) ----
m4 = pd.read_csv(f4m); g = m4[m4.label == "bonafide"].set_index("src_utt").gender
lr = I[(I.set == "f4") & (I.key == "bonafide")].copy(); lr["gender"] = lr.src_utt.map(g)
s_lr = clf.decision_function(E[lr.index.values]); lr["flag"] = s_lr <= THR
res["librispeech_by_gender"] = {k: {"n": int(len(d)), "flagged_as_fake_%": round(d.flag.mean() * 100, 1), "CI95": boot(d.flag)} for k, d in lr.groupby("gender")}
log(res["librispeech_by_gender"])

# ---- (b) Speech Accent Archive: same paragraph read by speakers with different native languages ----
meta = pd.read_csv(f"{SAA}/speakers_all.csv")
meta = meta[meta["file_missing?"].astype(str).str.upper() != "TRUE"].copy()
meta["sex"] = meta.sex.replace({"famale": "female"})
meta["path"] = meta.filename.map(lambda f: (glob.glob(f"{SAA}/**/{f}.mp3", recursive=True) or [None])[0])
meta = meta.dropna(subset=["path"]); log("SAA speakers with audio", len(meta))
dev = torch.device("cuda"); w2v = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(dev).eval()
W = 64000
def windows(p):
    x, _ = librosa.load(p, sr=16000, mono=True)
    xt, _ = librosa.effects.trim(x, top_db=40); x = xt if len(xt) >= 1600 else x
    x = np.clip(x * (10 ** (-23 / 20) / (np.sqrt((x ** 2).mean()) + 1e-8)), -1, 1)
    if len(x) < W: x = np.tile(x, W // max(len(x), 1) + 1)[:W]
    return np.stack([x[i:i + W] for i in range(0, len(x) - W + 1, W // 2)])
scores = []
with torch.no_grad():
    for k, p in enumerate(meta.path):
        try:
            xb = torch.from_numpy(windows(p)).to(dev)
            xb = (xb - xb.mean(1, keepdim=True)) / (xb.std(1, keepdim=True) + 1e-7)
            with torch.autocast("cuda", dtype=torch.float16):
                h = w2v(xb, output_hidden_states=True).hidden_states[4].mean(1).float().cpu().numpy()
            scores.append(float(clf.decision_function(h).mean()))
        except Exception as ex:
            scores.append(np.nan)
        if k % 300 == 0: log("saa", k)
meta["score"] = scores; meta = meta.dropna(subset=["score"]); meta["flag"] = meta.score <= THR
meta.drop(columns=["path"]).to_csv(f"{OUT}/f7_saa_scores.csv", index=False)
res["saa_overall"] = {"n": int(len(meta)), "flagged_as_fake_%": round(meta.flag.mean() * 100, 1), "CI95": boot(meta.flag)}
res["saa_by_sex"] = {k: {"n": int(len(d)), "flagged_as_fake_%": round(d.flag.mean() * 100, 1), "CI95": boot(d.flag)} for k, d in meta.groupby("sex")}
res["saa_native_english_vs_not"] = {k: {"n": int(len(d)), "flagged_as_fake_%": round(d.flag.mean() * 100, 1), "CI95": boot(d.flag)}
                                    for k, d in meta.groupby(meta.native_language.eq("english").map({True: "native_english", False: "non_native"}))}
big = meta.native_language.value_counts(); big = big[big >= 30].index
res["saa_by_native_language_n>=30"] = {k: {"n": int(len(d)), "flagged_as_fake_%": round(d.flag.mean() * 100, 1), "CI95": boot(d.flag),
                                            "median_score": round(float(d.score.median()), 2)}
                                        for k, d in meta[meta.native_language.isin(big)].groupby("native_language")}
res["saa_by_native_language_n>=30"] = dict(sorted(res["saa_by_native_language_n>=30"].items(), key=lambda kv: -kv[1]["flagged_as_fake_%"]))
res["runtime_s"] = round(time.time() - T0)
json.dump(res, open(f"{OUT}/f7_report.json", "w"), indent=1); log(json.dumps(res, indent=1)); log("DONE")
