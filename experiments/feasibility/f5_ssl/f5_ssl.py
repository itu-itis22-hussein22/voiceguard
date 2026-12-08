"""F5: frozen wav2vec2-base embeddings + logistic regression. Raw vs canonical preprocessing. CPU latency."""
import os, sys, glob, json, time, subprocess
import numpy as np, pandas as pd, soundfile as sf, librosa, torch
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Model
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
T0 = time.time(); OUT = "/kaggle/working"; rng = np.random.default_rng(0)
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
ASV = "/kaggle/input/datasets/hahunavth/asvspoof2019-la/LA"
ITW = "/kaggle/input/datasets/abdallamohamed312/in-the-wild-audio-deepfake"
F4 = os.path.dirname(glob.glob("/kaggle/input/**/audio/manifest.csv", recursive=True)[0])
log("F4 dir", F4)

# ---------- sample sets ----------
pf = {"train": "train.trn", "dev": "dev.trl", "eval": "eval.trl"}
def asv(sp):
    d = pd.read_csv(f"{ASV}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{pf[sp]}.txt", sep=" ", header=None,
                    names=["speaker", "utt", "_", "attack", "key"])
    d["path"] = f"{ASV}/ASVspoof2019_LA_{sp}/flac/" + d.utt + ".flac"; return d
def take(d, nb, ns, seed=0):
    b = d[d.key == "bonafide"]; s = d[d.key == "spoof"]
    return pd.concat([b.sample(min(nb, len(b)), random_state=seed), s.groupby("attack", group_keys=False).apply(
        lambda g: g.sample(min(len(g), ns // s.attack.nunique()), random_state=seed))])
sets = {"asv_train": take(asv("train"), 2580, 5000), "asv_dev": take(asv("dev"), 1000, 2000),
        "asv_eval": take(asv("eval"), 2000, 8000)}
meta = pd.read_csv(f"{ITW}/meta.csv")
files = {os.path.basename(p): p for p in glob.glob(f"{ITW}/release_in_the_wild/**/*.wav", recursive=True)}
meta = meta.assign(path=meta["file"].map(files), key=meta.label.map({"bona-fide": "bonafide", "spoof": "spoof"}), attack="itw")
sets["itw"] = meta.dropna(subset=["path"]).sample(6000, random_state=0)
m4 = pd.read_csv(f"{F4}/manifest.csv")
sets["f4"] = m4.assign(path=F4 + "/" + m4.file, attack=m4.generator, key=m4.label)
A = pd.concat([d.assign(set=k)[["set", "path", "key", "attack"]] for k, d in sets.items()], ignore_index=True)
log(A.groupby(["set", "key"]).size())

CUT = 64000
def pad(x): return x[:CUT] if len(x) >= CUT else np.tile(x, CUT // max(len(x), 1) + 1)[:CUT]
def load(p, canon):
    x, sr = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1)
    if sr != 16000: x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    if canon:
        xt, _ = librosa.effects.trim(x, top_db=40); x = xt if len(xt) >= 1600 else x
        x = x * (10 ** (-23 / 20) / (np.sqrt((x ** 2).mean()) + 1e-8)); x = np.clip(x, -1, 1)
    return pad(x)
class DS(Dataset):
    def __init__(s, p): s.p = p
    def __len__(s): return len(s.p)
    def __getitem__(s, i): return torch.from_numpy(load(s.p[i], False)), torch.from_numpy(load(s.p[i], True))

dev = torch.device("cuda")
w2v = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(dev).eval()
def emb(model, x):
    x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
    hs = model(x, output_hidden_states=True).hidden_states
    return torch.stack([h.mean(1) for h in hs], 1)  # (B, 13, 768)
E = {"raw": [], "canon": []}
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for bi, (xr, xc) in enumerate(DataLoader(DS(A.path.tolist()), batch_size=64, num_workers=4)):
        E["raw"].append(emb(w2v, xr.to(dev)).float().cpu().numpy().astype(np.float16))
        E["canon"].append(emb(w2v, xc.to(dev)).float().cpu().numpy().astype(np.float16))
        if bi % 50 == 0: log("batch", bi)
E = {k: np.concatenate(v) for k, v in E.items()}
log("embeddings", E["raw"].shape)

def eer(bona, spoof):
    s = np.concatenate([bona, spoof]); y = np.r_[np.ones(len(bona)), np.zeros(len(spoof))]
    o = np.argsort(s); y = y[o]; s = s[o]
    frr = np.r_[0, np.cumsum(y) / y.sum()]; far = np.r_[1, 1 - np.cumsum(1 - y) / (1 - y).sum()]
    i = np.argmin(np.abs(frr - far)); return float((frr[i] + far[i]) / 2 * 100), float(s[max(i - 1, 0)])

y = (A.key == "bonafide").values
idx = {k: np.where(A.set == k)[0] for k in sets}
res = {"per_layer": {}, "best": {}}
for var in ["raw", "canon"]:
    res["per_layer"][var] = {}
    for L in range(13):
        X = E[var][:, L, :].astype(np.float32)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
        clf.fit(X[idx["asv_train"]], y[idx["asv_train"]])
        r = {}
        for k in ["asv_dev", "asv_eval", "itw"]:
            sc = clf.decision_function(X[idx[k]]); r[k] = round(eer(sc[y[idx[k]]], sc[~y[idx[k]]])[0], 2)
        res["per_layer"][var][L] = r
    best = min(range(13), key=lambda L: res["per_layer"][var][L]["asv_dev"])
    X = E[var][:, best, :].astype(np.float32)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")).fit(X[idx["asv_train"]], y[idx["asv_train"]])
    sc = clf.decision_function(X); A[f"score_{var}"] = sc
    _, thr = eer(sc[idx["asv_dev"]][y[idx["asv_dev"]]], sc[idx["asv_dev"]][~y[idx["asv_dev"]]])
    b = {"layer_chosen_on_dev": best}
    for k in ["asv_eval", "itw"]:
        s, yy = sc[idx[k]], y[idx[k]]
        b[k] = {"EER": round(eer(s[yy], s[~yy])[0], 2), "FRR_at_dev_thr_%": round(float((s[yy] <= thr).mean() * 100), 1),
                "FAR_at_dev_thr_%": round(float((s[~yy] > thr).mean() * 100), 1)}
    f4 = A.iloc[idx["f4"]]; s4 = sc[idx["f4"]]; real = s4[(f4.key == "bonafide").values]
    b["f4_librispeech_real_FRR_at_dev_thr_%"] = round(float((real <= thr).mean() * 100), 1)
    for g in sorted(f4[f4.key == "spoof"].attack.unique()):
        fk = s4[(f4.attack == g).values]
        b[f"f4_{g}"] = {"EER_vs_librispeech_real": round(eer(real, fk)[0], 2),
                        "fakes_missed_at_dev_thr_%": round(float((fk > thr).mean() * 100), 1)}
    res["best"][var] = b
log(json.dumps(res["best"], indent=1))

# ---------- AASIST on F4 audio (same dev threshold logic, raw and trimmed) ----------
try:
    subprocess.run("git clone -q https://github.com/clovaai/aasist /tmp/aasist", shell=True, check=True)
    sys.path.insert(0, "/tmp/aasist"); from models.AASIST import Model
    cfg = json.load(open("/tmp/aasist/config/AASIST.conf"))
    am = Model(cfg["model_config"]).to(dev).eval(); am.load_state_dict(torch.load("/tmp/aasist/models/weights/AASIST.pth", map_location=dev))
    def a_pad(x, n=64600): return x[:n] if len(x) >= n else np.tile(x, n // max(len(x), 1) + 1)[:n]
    sub = A[A.set.isin(["asv_dev", "f4"])].copy(); out = {"raw": [], "trim": []}
    with torch.no_grad():
        for p in sub.path:
            x, sr = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1)
            if sr != 16000: x = librosa.resample(x, orig_sr=sr, target_sr=16000)
            xt, _ = librosa.effects.trim(x, top_db=40)
            for k, v in [("raw", x), ("trim", xt if len(xt) >= 1600 else x)]:
                out[k].append(float(am(torch.from_numpy(a_pad(v))[None].to(dev))[1][0, 1]))
    ra = {}
    for k in out:
        sub[f"aasist_{k}"] = out[k]; dvs = sub[sub.set == "asv_dev"]
        _, thr = eer(dvs[dvs.key == "bonafide"][f"aasist_{k}"].values, dvs[dvs.key == "spoof"][f"aasist_{k}"].values)
        f4 = sub[sub.set == "f4"]; real = f4[f4.key == "bonafide"][f"aasist_{k}"].values
        ra[k] = {"librispeech_real_FRR_at_dev_thr_%": round(float((real <= thr).mean() * 100), 1)}
        for g in sorted(f4[f4.key == "spoof"].attack.unique()):
            fk = f4[f4.attack == g][f"aasist_{k}"].values
            ra[k][g] = {"EER_vs_librispeech_real": round(eer(real, fk)[0], 2), "fakes_missed_at_dev_thr_%": round(float((fk > thr).mean() * 100), 1)}
    res["aasist_on_f4"] = ra; log(json.dumps(ra, indent=1))
except Exception as ex:
    res["aasist_on_f4_error"] = repr(ex)

# ---------- latency on CPU (4 s clip) ----------
torch.set_num_threads(4); cpu = torch.device("cpu"); w2c = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").eval()
p = sets["itw"].path.iloc[0]; lat = {"cpu_threads": 4, "cpu_model": subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip()}
t = []
for i in range(23):
    s = time.time(); x = torch.from_numpy(load(p, True))[None]
    with torch.no_grad(): e = emb(w2c, x)
    t.append(time.time() - s)
lat["w2v2_base_preproc_plus_embed_ms_median"] = round(float(np.median(t[3:]) * 1000), 1)
lat["w2v2_base_ms_p95"] = round(float(np.percentile(t[3:], 95) * 1000), 1)
res["latency"] = lat; log(lat)
A.drop(columns=["path"]).to_csv(f"{OUT}/f5_scores.csv", index=False)
res["runtime_s"] = round(time.time() - T0)
json.dump(res, open(f"{OUT}/f5_report.json", "w"), indent=1); log("DONE")
