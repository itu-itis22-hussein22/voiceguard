"""F1-F3 LITE (subset, AASIST only): pretrained AASIST / AASIST-L on ASVspoof2019 LA dev+eval and In-the-Wild, raw vs silence-trimmed."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import sys, json, time, glob, subprocess
import numpy as np, pandas as pd, soundfile as sf, torch, librosa
from torch.utils.data import Dataset, DataLoader
T0 = time.time(); OUT = "/kaggle/working"
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
subprocess.run("git clone -q https://github.com/clovaai/aasist /tmp/aasist", shell=True, check=True)
sys.path.insert(0, "/tmp/aasist")
from models.AASIST import Model
log("weights:", os.listdir("/tmp/aasist/models/weights"))

ASV = "/kaggle/input/datasets/hahunavth/asvspoof2019-la/LA"
ITW = "/kaggle/input/datasets/abdallamohamed312/in-the-wild-audio-deepfake"
dev = torch.device("cuda")
gpu = {"AASIST": torch.device("cuda:0"), "AASIST-L": torch.device(f"cuda:{min(1, torch.cuda.device_count()-1)}")}
models = {}
for name in ["AASIST"]:
    cfg = json.load(open(f"/tmp/aasist/config/{name}.conf"))
    m = Model(cfg["model_config"]).to(gpu[name])
    m.load_state_dict(torch.load(f"/tmp/aasist/models/weights/{name}.pth", map_location=gpu[name]))
    models[name] = m.eval()
    log(name, "params", sum(p.numel() for p in m.parameters()))

# ---- trial lists ----
trials = []
pf = {"dev": "dev.trl", "eval": "eval.trl"}
for sp in ["dev", "eval"]:
    d = pd.read_csv(f"{ASV}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{pf[sp]}.txt", sep=" ", header=None,
                    names=["speaker", "utt", "_", "attack", "key"])
    d["set"] = f"asv_{sp}"; d["path"] = f"{ASV}/ASVspoof2019_LA_{sp}/flac/" + d.utt + ".flac"
    trials.append(d[["set", "utt", "speaker", "attack", "key", "path"]])
meta = pd.read_csv(f"{ITW}/meta.csv")
files = {os.path.basename(p): p for p in glob.glob(f"{ITW}/release_in_the_wild/**/*.wav", recursive=True)}
meta = meta.assign(set="itw", utt=meta["file"], attack="-", path=meta["file"].map(files),
                   key=meta.label.map({"bona-fide": "bonafide", "spoof": "spoof"}))
trials.append(meta[["set", "utt", "speaker", "attack", "key", "path"]].dropna(subset=["path"]))
T = pd.concat(trials, ignore_index=True)
# LITE: all eval bona fide + ~8000 spoof stratified over 13 attacks; dev 1000/3000; ITW 4000
def _sub(d, nb, ns):
    b = d[d.key == "bonafide"]; sp = d[d.key == "spoof"]
    return pd.concat([b.sample(min(nb, len(b)), random_state=0),
                      sp.groupby("attack", group_keys=False).apply(lambda g: g.sample(min(len(g), ns // sp.attack.nunique()), random_state=0))])
T = pd.concat([_sub(T[T.set == "asv_dev"], 1000, 3000), _sub(T[T.set == "asv_eval"], 7355, 8000),
               T[T.set == "itw"].sample(4000, random_state=0)], ignore_index=True)
log(T.groupby(["set", "key"]).size())

CUT = 64600
def pad(x):
    if len(x) >= CUT: return x[:CUT]
    return np.tile(x, CUT // max(len(x), 1) + 1)[:CUT]

class DS(Dataset):
    def __init__(s, paths): s.p = paths
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        x, sr = sf.read(s.p[i], dtype="float32", always_2d=True); x = x.mean(1)
        if sr != 16000: x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        xt, _ = librosa.effects.trim(x, top_db=40)
        if len(xt) < 1600: xt = x  # don't trim to nothing
        return torch.from_numpy(pad(x)), torch.from_numpy(pad(xt)), len(x) / 16000, len(xt) / 16000

dl = DataLoader(DS(T.path.tolist()), batch_size=32, num_workers=4, pin_memory=True)
S = {f"{m}_{v}": [] for m in models for v in ["raw", "trim"]}; durs = []
with torch.no_grad():
    for bi, (xr, xt, d0, d1) in enumerate(dl):
        for name, m in models.items():
            g = gpu[name]
            S[f"{name}_raw"].append(m(xr.to(g, non_blocking=True))[1][:, 1].float().cpu().numpy())
            S[f"{name}_trim"].append(m(xt.to(g, non_blocking=True))[1][:, 1].float().cpu().numpy())
        durs.append(np.stack([d0.numpy(), d1.numpy()], 1))
        if bi % 200 == 0: log(f"batch {bi}/{len(dl)}")
for k in S: T[k] = np.concatenate(S[k])
D = np.concatenate(durs); T["dur"] = D[:, 0]; T["dur_trim"] = D[:, 1]
T.drop(columns=["path"]).to_csv(f"{OUT}/aasist_scores.csv", index=False)
log("scoring done")

# ---- metrics (score: higher = bona fide) ----
def eer(bona, spoof):
    s = np.concatenate([bona, spoof]); y = np.r_[np.ones(len(bona)), np.zeros(len(spoof))]
    o = np.argsort(s); y = y[o]; s = s[o]
    frr = np.r_[0, np.cumsum(y) / y.sum()]          # bona rejected if score <= thr
    far = np.r_[1, 1 - np.cumsum(1 - y) / (1 - y).sum()]  # spoof accepted
    i = np.argmin(np.abs(frr - far)); thr = s[max(i - 1, 0)]
    return float((frr[i] + far[i]) / 2 * 100), float(thr)
def rates(bona, spoof, thr):
    return {"FRR_bonafide_rejected_%": float((bona <= thr).mean() * 100), "FAR_spoof_accepted_%": float((spoof > thr).mean() * 100)}

res = {}
for col in S:
    r = {}; dv = T[T.set == "asv_dev"]
    e_dev, thr = eer(dv[dv.key == "bonafide"][col].values, dv[dv.key == "spoof"][col].values)
    r["dev_EER"] = round(e_dev, 3)
    for st in ["asv_eval", "itw"]:
        d = T[T.set == st]; b, s = d[d.key == "bonafide"][col].values, d[d.key == "spoof"][col].values
        e, _ = eer(b, s)
        r[st] = {"EER": round(e, 3), "at_dev_threshold": {k: round(v, 2) for k, v in rates(b, s, thr).items()}}
    ev = T[T.set == "asv_eval"]; b = ev[ev.key == "bonafide"][col].values
    r["asv_eval_per_attack_EER"] = {a: round(eer(b, g[col].values)[0], 2) for a, g in ev[ev.key == "spoof"].groupby("attack")}
    res[col] = r
# gender (eval only; speakers mapped through ASV enrollment protocols)
g = {}
for sex in ["female", "male"]:
    for line in open(f"{ASV}/ASVspoof2019_LA_asv_protocols/ASVspoof2019.LA.asv.eval.{sex}.trn.txt"):
        g[line.split()[0]] = sex
ev = T[T.set == "asv_eval"].assign(g=lambda d: d.speaker.map(g))
for col in S:
    _, thr_all = eer(ev[ev.key == "bonafide"][col].values, ev[ev.key == "spoof"][col].values)
    res[col]["asv_eval_by_gender"] = {sx: {"EER": round(eer(d[d.key == "bonafide"][col].values, d[d.key == "spoof"][col].values)[0], 3),
        **{k: round(v, 2) for k, v in rates(d[d.key == "bonafide"][col].values, d[d.key == "spoof"][col].values, thr_all).items()},
        "n": len(d)} for sx, d in ev.groupby("g")}

# ---- official min t-DCF via the repo's evaluation code ----
try:
    from evaluation import calculate_tDCF_EER
    asv_scores = f"{ASV}/ASVspoof2019_LA_asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"
    for col in S:
        fn = f"/tmp/cm_{col}.txt"
        with open(fn, "w") as f:
            for _, row in ev.iterrows():
                f.write(f"{row.utt} {row.attack} {row.key} {row[col]}\n")
        e, t = calculate_tDCF_EER(fn, asv_scores, f"/tmp/tdcf_{col}.txt")
        res[col]["asv_eval_official"] = {"EER": round(float(e), 3), "min_tDCF": round(float(t), 4)}
except Exception as ex:
    res["tdcf_error"] = repr(ex)

res["durations_median_s"] = T.groupby(["set", "key"])[["dur", "dur_trim"]].median().round(2).reset_index().to_dict(orient="records")
res["runtime_s"] = round(time.time() - T0)
json.dump(res, open(f"{OUT}/f1_f3_report.json", "w"), indent=1)
log(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "asv_eval_per_attack_EER"} if isinstance(v, dict) else v
                for k, v in res.items() if k != "durations_median_s"}, indent=1))
log("DONE")
