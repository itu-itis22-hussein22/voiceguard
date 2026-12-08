"""F6: (a) does retraining the head with a few new-generator samples recover detection (and does it forget)?
(b) do label-free drift signals (embedding / score) notice ITW, Piper, Kokoro?  Canonical preprocessing only."""
import os, glob, json, time
import numpy as np, pandas as pd, soundfile as sf, librosa, torch
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Model
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp
T0 = time.time(); OUT = "/kaggle/working"
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
ASV = "/kaggle/input/datasets/hahunavth/asvspoof2019-la/LA"
ITW = "/kaggle/input/datasets/abdallamohamed312/in-the-wild-audio-deepfake"
F4 = os.path.dirname(glob.glob("/kaggle/input/**/audio/manifest.csv", recursive=True)[0])
LAYERS = [4, 10]

pf = {"train": "train.trn", "dev": "dev.trl", "eval": "eval.trl"}
def asv(sp):
    d = pd.read_csv(f"{ASV}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{pf[sp]}.txt", sep=" ", header=None, names=["speaker", "utt", "_", "attack", "key"])
    d["path"] = f"{ASV}/ASVspoof2019_LA_{sp}/flac/" + d.utt + ".flac"; return d
def take(d, nb, ns):
    b = d[d.key == "bonafide"]; s = d[d.key == "spoof"]
    return pd.concat([b.sample(min(nb, len(b)), random_state=0), s.groupby("attack", group_keys=False).apply(lambda g: g.sample(min(len(g), ns // s.attack.nunique()), random_state=0))])
sets = {"asv_train": take(asv("train"), 2580, 5000), "asv_dev": take(asv("dev"), 1000, 2000), "asv_eval": take(asv("eval"), 2000, 8000)}
meta = pd.read_csv(f"{ITW}/meta.csv")
files = {os.path.basename(p): p for p in glob.glob(f"{ITW}/release_in_the_wild/**/*.wav", recursive=True)}
meta = meta.assign(path=meta["file"].map(files), key=meta.label.map({"bona-fide": "bonafide", "spoof": "spoof"}), attack="itw")
sets["itw"] = meta.dropna(subset=["path"]).sample(4000, random_state=0)
m4 = pd.read_csv(f"{F4}/manifest.csv")
m4["src_speaker"] = m4.src_utt.str.split("-").str[0]
spk = sorted(m4.src_speaker.unique()); rs = np.random.default_rng(0); rs.shuffle(spk)
# speaker-disjoint split of LibriSpeech source utterances -> fakes of the same sentences follow their source
pool_spk = set(spk[: len(spk) // 2])
m4["part"] = np.where(m4.src_speaker.isin(pool_spk), "pool", "test")
sets["f4"] = m4.assign(path=F4 + "/" + m4.file, attack=m4.generator, key=m4.label)
A = pd.concat([d.assign(set=k)[["set", "path", "key", "attack"] + (["part", "src_utt"] if k == "f4" else [])] for k, d in sets.items()], ignore_index=True)
log(A.groupby(["set", "key"]).size()); log(A[A.set == "f4"].groupby(["part", "attack"]).size())

CUT = 64000
def load(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1)
    if sr != 16000: x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    xt, _ = librosa.effects.trim(x, top_db=40); x = xt if len(xt) >= 1600 else x
    x = np.clip(x * (10 ** (-23 / 20) / (np.sqrt((x ** 2).mean()) + 1e-8)), -1, 1)
    return x[:CUT] if len(x) >= CUT else np.tile(x, CUT // max(len(x), 1) + 1)[:CUT]
class DS(Dataset):
    def __init__(s, p): s.p = p
    def __len__(s): return len(s.p)
    def __getitem__(s, i): return torch.from_numpy(load(s.p[i]))
dev = torch.device("cuda"); w2v = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(dev).eval()
E = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for x in DataLoader(DS(A.path.tolist()), batch_size=64, num_workers=4):
        x = x.to(dev); x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
        hs = w2v(x, output_hidden_states=True).hidden_states
        E.append(torch.stack([hs[L].mean(1) for L in LAYERS], 1).float().cpu().numpy())
E = np.concatenate(E); log("emb", E.shape)
np.save(f"{OUT}/f6_embeddings_layers4_10.npy", E.astype(np.float16)); A.drop(columns=["path"]).to_csv(f"{OUT}/f6_index.csv", index=False)

def eer(b, s):
    sc = np.concatenate([b, s]); y = np.r_[np.ones(len(b)), np.zeros(len(s))]; o = np.argsort(sc); y = y[o]; sc = sc[o]
    frr = np.r_[0, np.cumsum(y) / y.sum()]; far = np.r_[1, 1 - np.cumsum(1 - y) / (1 - y).sum()]
    i = np.argmin(np.abs(frr - far)); return float((frr[i] + far[i]) / 2 * 100), float(sc[max(i - 1, 0)])
y = (A.key == "bonafide").values
def ix(cond): return np.where(cond)[0]
I = {k: ix(A.set == k) for k in ["asv_train", "asv_dev", "asv_eval", "itw"]}
f4 = A.set == "f4"
real_test = ix(f4 & (A.part == "test") & (A.key == "bonafide"))
res = {"adapt": {}, "drift": {}}
for li, L in enumerate(LAYERS):
    X = E[:, li, :]
    def run(extra_idx):
        tr = np.r_[I["asv_train"], extra_idx]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced")).fit(X[tr], y[tr])
        s = clf.decision_function(X); _, thr = eer(s[I["asv_dev"]][y[I["asv_dev"]]], s[I["asv_dev"]][~y[I["asv_dev"]]])
        out = {k: round(eer(s[I[k]][y[I[k]]], s[I[k]][~y[I[k]]])[0], 2) for k in ["asv_eval", "itw"]}
        out["librispeech_real_test_FRR_%"] = round(float((s[real_test] <= thr).mean() * 100), 1)
        for g in ["piper", "kokoro"]:
            ft = ix(f4 & (A.part == "test") & (A.attack == g))
            out[g] = {"EER_vs_real": round(eer(s[real_test], s[ft])[0], 2), "missed_%": round(float((s[ft] > thr).mean() * 100), 1)}
        return out, s
    res["adapt"][f"layer{L}"] = {}
    for gen in ["piper", "kokoro"]:
        for k in [0, 10, 50, 150]:
            rng = np.random.default_rng(k)
            pool_f = ix(f4 & (A.part == "pool") & (A.attack == gen)); pool_r = ix(f4 & (A.part == "pool") & (A.key == "bonafide"))
            extra = np.r_[rng.choice(pool_f, min(k, len(pool_f)), replace=False), rng.choice(pool_r, min(k, len(pool_r)), replace=False)] if k else np.array([], int)
            o, s = run(extra.astype(int)); res["adapt"][f"layer{L}"][f"+{gen}_{k}"] = o
            if k == 0 and gen == "piper": base_scores = s
            log(L, gen, k, o)
    # (b) label-free drift: reference = ASV dev embeddings / scores; domain-classifier AUC (0.5 = no drift)
    ref = I["asv_dev"]; d = {}
    for name, tgt in {"asv_eval(unseen attacks)": I["asv_eval"], "itw": I["itw"],
                      "librispeech_real": ix(f4 & (A.key == "bonafide")), "piper": ix(f4 & (A.attack == "piper")), "kokoro": ix(f4 & (A.attack == "kokoro"))}.items():
        n = min(len(ref), len(tgt), 900); r = np.random.default_rng(1)
        a, b = r.choice(ref, n, replace=False), r.choice(tgt, n, replace=False)
        Xd = np.r_[X[a], X[b]]; yd = np.r_[np.zeros(n), np.ones(n)]
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)), Xd, yd, cv=5, method="decision_function")
        d[name] = {"embedding_drift_AUC": round(float(roc_auc_score(yd, p)), 3),
                   "score_drift_KS": round(float(ks_2samp(base_scores[a], base_scores[b]).statistic), 3),
                   "mean_score_ref": round(float(base_scores[a].mean()), 2), "mean_score_target": round(float(base_scores[b].mean()), 2)}
    # mixing: only 10% of traffic is the new generator -> does a 500-request window show drift?
    for g in ["piper", "kokoro"]:
        r = np.random.default_rng(2); win = 500; nnew = int(0.1 * win)
        refw = r.choice(ref, win, replace=False)
        cur = np.r_[r.choice(I["asv_dev"], win - nnew, replace=False), r.choice(ix(f4 & (A.attack == g)), nnew, replace=False)]
        cur2 = r.choice(I["asv_dev"], win, replace=False)  # no-drift control window
        for nm, c in [(f"{g}_10pct_window", cur), ("control_no_drift", cur2)]:
            Xd = np.r_[X[refw], X[c]]; yd = np.r_[np.zeros(win), np.ones(win)]
            p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)), Xd, yd, cv=5, method="decision_function")
            d[nm] = {"embedding_drift_AUC": round(float(roc_auc_score(yd, p)), 3), "score_drift_KS": round(float(ks_2samp(base_scores[refw], base_scores[c]).statistic), 3)}
    res["drift"][f"layer{L}"] = d; log(L, json.dumps(d, indent=1))
res["runtime_s"] = round(time.time() - T0)
json.dump(res, open(f"{OUT}/f6_report.json", "w"), indent=1); log("DONE")
