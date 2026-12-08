"""F0 - Veri kontrolü: sayılar, format, cinsiyet, kısayol istatistikleri."""
import os, glob, json, subprocess, sys, tarfile, urllib.request, time
from collections import Counter
from multiprocessing import Pool
import numpy as np, pandas as pd, soundfile as sf
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "remotezip"], check=False)

OUT = "/kaggle/working"; R = {}; T0 = time.time()
ASV = "/kaggle/input/datasets/hahunavth/asvspoof2019-la/LA"
ITW = "/kaggle/input/datasets/abdallamohamed312/in-the-wild-audio-deepfake"
rng = np.random.default_rng(0)
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ---------- ASVspoof 2019 LA ----------
log("ASVspoof protocols")
official = {"train": (2580, 22800), "dev": (2548, 22296), "eval": (7355, 63882)}
pfile = {"train": "train.trn", "dev": "dev.trl", "eval": "eval.trl"}
rows = []
for sp in ["train", "dev", "eval"]:
    p = f"{ASV}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{pfile[sp]}.txt"
    df = pd.read_csv(p, sep=" ", header=None, names=["speaker", "utt", "_", "attack", "key"])
    df["split"] = sp
    df["path"] = f"{ASV}/ASVspoof2019_LA_{sp}/flac/" + df.utt + ".flac"
    rows.append(df)
asv = pd.concat(rows, ignore_index=True)
asv["exists"] = [os.path.exists(p) for p in asv.path]
# gender from ASV enrollment protocols (dev/eval only)
g = {}
for sp in ["dev", "eval"]:
    for sex in ["female", "male"]:
        p = f"{ASV}/ASVspoof2019_LA_asv_protocols/ASVspoof2019.LA.asv.{sp}.{sex}.trn.txt"
        for line in open(p):
            g[line.split()[0]] = "F" if sex == "female" else "M"
asv["gender"] = asv.speaker.map(g).fillna("unknown")
asvr = {}
for sp, d in asv.groupby("split"):
    bona, spoof = int((d.key == "bonafide").sum()), int((d.key == "spoof").sum())
    asvr[sp] = {"bonafide": bona, "spoof": spoof, "official": official[sp],
                "counts_match": (bona, spoof) == official[sp],
                "files_missing": int((~d.exists).sum()),
                "attacks": sorted(d.loc[d.key == "spoof", "attack"].unique().tolist()),
                "speakers": int(d.speaker.nunique()),
                "gender_counts_bonafide": d[d.key == "bonafide"].gender.value_counts().to_dict(),
                "gender_counts_all": d.gender.value_counts().to_dict()}
R["asvspoof"] = asvr
asv.drop(columns=["_"]).to_csv(f"{OUT}/asv_manifest.csv", index=False)
log(json.dumps(asvr, indent=1))

# ---------- In-the-Wild ----------
log("In-the-Wild")
meta = pd.read_csv(f"{ITW}/meta.csv")
log("kaggle meta columns", meta.columns.tolist(), meta.shape)
files = {os.path.basename(p): p for p in glob.glob(f"{ITW}/release_in_the_wild/**/*.wav", recursive=True)}
folders = Counter(os.path.basename(os.path.dirname(p)) for p in files.values())
meta["path"] = meta["file"].map(files)
meta["folder"] = meta.path.map(lambda p: os.path.basename(os.path.dirname(p)) if isinstance(p, str) else None)
itw = {"n_meta_rows": len(meta), "n_wav_files": len(files), "folders": dict(folders),
       "label_counts": meta.label.value_counts().to_dict(),
       "speakers": int(meta.speaker.nunique()),
       "missing_files": int(meta.path.isna().sum())}
lab2folder = {"spoof": "fake", "bona-fide": "real"}
itw["folder_label_mismatch"] = int((meta.label.map(lab2folder) != meta.folder).sum())
# compare with the ORIGINAL meta.csv inside the official HF zip (range requests, no full download)
try:
    from remotezip import RemoteZip
    url = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"
    with RemoteZip(url) as z:
        names = z.namelist()
        mname = [n for n in names if n.endswith("meta.csv")][0]
        z.extract(mname, "/tmp/orig")
        itw["official_zip_n_wav"] = sum(n.endswith(".wav") for n in names)
    orig = pd.read_csv(f"/tmp/orig/{mname}")
    m = orig.merge(meta[["file", "speaker", "label"]], on="file", how="outer", suffixes=("_orig", "_kaggle"), indicator=True)
    itw["official_meta_rows"] = len(orig)
    itw["official_label_counts"] = orig.label.value_counts().to_dict()
    itw["official_speakers"] = int(orig.speaker.nunique())
    itw["rows_only_in_one_side"] = int((m._merge != "both").sum())
    both = m[m._merge == "both"]
    itw["label_disagreements"] = int((both.label_orig != both.label_kaggle).sum())
    itw["speaker_disagreements"] = int((both.speaker_orig != both.speaker_kaggle).sum())
except Exception as e:
    itw["official_compare_error"] = repr(e)
R["in_the_wild"] = itw
meta.to_csv(f"{OUT}/itw_manifest.csv", index=False)
log(json.dumps(itw, indent=1))

# ---------- LibriSpeech test-clean ----------
log("LibriSpeech test-clean download")
try:
    url = "https://openslr.elda.org/resources/12/test-clean.tar.gz"
    urllib.request.urlretrieve(url, "/tmp/tc.tgz")
    with tarfile.open("/tmp/tc.tgz") as t: t.extractall("/tmp/ls")
    spk = {}
    for line in open("/tmp/ls/LibriSpeech/SPEAKERS.TXT"):
        if line.startswith(";"): continue
        parts = [x.strip() for x in line.split("|")]
        if len(parts) >= 3 and parts[2] == "test-clean": spk[parts[0]] = parts[1]
    lrows = []
    for tf in glob.glob("/tmp/ls/LibriSpeech/test-clean/*/*/*.trans.txt"):
        for line in open(tf):
            u, txt = line.strip().split(" ", 1)
            s = u.split("-")[0]
            lrows.append({"utt": u, "speaker": s, "gender": spk.get(s, "unknown"), "text": txt,
                          "path": f"{os.path.dirname(tf)}/{u}.flac"})
    lib = pd.DataFrame(lrows)
    R["librispeech_test_clean"] = {"utterances": len(lib), "speakers": int(lib.speaker.nunique()),
        "speakers_by_gender": lib.drop_duplicates("speaker").gender.value_counts().to_dict(),
        "utts_by_gender": lib.gender.value_counts().to_dict()}
except Exception as e:
    lib = None; R["librispeech_test_clean"] = {"error": repr(e)}
log(json.dumps(R["librispeech_test_clean"], indent=1))

# ---------- Format + shortcut statistics on samples ----------
def feats(path):
    try:
        info = sf.info(path)
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        hop = int(0.010 * sr); win = int(0.025 * sr)
        n = max(1, 1 + (len(x) - win) // hop)
        fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, max(0, win - len(x)))), win)[::hop][:n]
        e = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
        thr = e.max() - 40.0  # frames 40 dB below the loudest frame = silence
        voiced = np.where(e > thr)[0]
        lead = voiced[0] * hop / sr if len(voiced) else len(x) / sr
        trail = (n - 1 - voiced[-1]) * hop / sr if len(voiced) else 0.0
        X = np.abs(np.fft.rfft(x[: sr * 4])) ** 2
        f = np.fft.rfftfreq(min(len(x), sr * 4), 1 / sr)
        c = np.cumsum(X) / (X.sum() + 1e-12)
        return {"path": path, "sr": info.samplerate, "channels": info.channels, "format": info.format,
                "subtype": info.subtype, "duration": len(x) / sr, "lead_sil": lead, "trail_sil": trail,
                "sil_ratio": 1 - len(voiced) / n, "rms_dbfs": 10 * np.log10((x ** 2).mean() + 1e-10),
                "peak": float(np.abs(x).max()), "rolloff99_hz": float(f[np.searchsorted(c, 0.99)])}
    except Exception as ex:
        return {"path": path, "error": repr(ex)}

N = 1500
samples = []
for sp in ["train", "eval"]:
    for k in ["bonafide", "spoof"]:
        d = asv[(asv.split == sp) & (asv.key == k)]
        samples.append(d.sample(min(N, len(d)), random_state=0).assign(ds=f"asv_{sp}", label=k)[["ds", "label", "path"]])
for k, kk in [("bona-fide", "bonafide"), ("spoof", "spoof")]:
    d = meta[(meta.label == k) & meta.path.notna()]
    samples.append(d.sample(min(N, len(d)), random_state=0).assign(ds="itw", label=kk)[["ds", "label", "path"]])
if lib is not None:
    samples.append(lib.sample(N, random_state=0).assign(ds="librispeech", label="bonafide")[["ds", "label", "path"]])
S = pd.concat(samples, ignore_index=True)
log("computing features on", len(S), "files")
with Pool(os.cpu_count()) as pool:
    F = pd.DataFrame(pool.map(feats, S.path.tolist(), chunksize=16))
S = S.merge(F, on="path")
S.to_csv(f"{OUT}/shortcut_stats.csv", index=False)

fmt = S.groupby("ds").agg(sr=("sr", lambda v: dict(Counter(v))), channels=("channels", lambda v: dict(Counter(v))),
                          subtype=("subtype", lambda v: dict(Counter(v))), format=("format", lambda v: dict(Counter(v))))
R["format"] = {ds: {c: fmt.loc[ds, c] for c in fmt.columns} for ds in fmt.index}
R["read_errors"] = int(S["error"].notna().sum()) if "error" in S else 0

from sklearn.metrics import roc_auc_score
cols = ["duration", "lead_sil", "trail_sil", "sil_ratio", "rms_dbfs", "peak", "rolloff99_hz"]
summ, auc = {}, {}
for ds, d in S.groupby("ds"):
    summ[ds] = d.groupby("label")[cols].median().round(3).to_dict(orient="index")
    if d.label.nunique() == 2:
        y = (d.label == "spoof").astype(int)
        # single-feature AUC, folded to >=0.5: 0.5 = no information, 1.0 = perfect shortcut
        auc[ds] = {c: round(max(a, 1 - a), 3) for c in cols for a in [roc_auc_score(y, d[c].fillna(0))]}
R["shortcut_medians"] = summ
R["shortcut_single_feature_auc"] = auc
# do the shortcut features alone separate classes? (simple model, 5-fold)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
R["shortcut_all_features_auc_cv"] = {}
for ds, d in S.groupby("ds"):
    if d.label.nunique() == 2:
        R["shortcut_all_features_auc_cv"][ds] = round(float(cross_val_score(GradientBoostingClassifier(),
            d[cols].fillna(0), (d.label == "spoof").astype(int), cv=5, scoring="roc_auc").mean()), 3)
if lib is not None:
    lib.to_csv(f"{OUT}/librispeech_test_clean_manifest.csv", index=False)
R["runtime_s"] = round(time.time() - T0)
json.dump(R, open(f"{OUT}/f0_report.json", "w"), indent=1, default=str)
log(json.dumps({k: R[k] for k in ["format", "shortcut_medians", "shortcut_single_feature_auc", "shortcut_all_features_auc_cv"]}, indent=1, default=str))
log("DONE")
