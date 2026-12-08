"""K2 — embedding cache. Every audio file is read ONCE: audio statistics + canonical preprocessing +
frozen wav2vec2-base hidden states (mean over time) for several layers.

PARAMS["PART"] = "asv"   -> ASVspoof 2019 LA (train / dev -> asv_calib, asv_val / eval)
PARAMS["PART"] = "other" -> In-the-Wild, Speech Accent Archive, K1 LibriSpeech + TTS (+ AASIST scores)

Outputs (OUT_DIR):
  meta_<part>.csv            one row per file, same order as the embedding rows; ok=False rows failed to load
  emb_<part>_L<layer>.npy    float16 [n_files, 768] for each layer in LAYERS
  aasist_other.csv           (part=other) AASIST bona-fide score (higher = real) for LibriSpeech/TTS files
  k2_<part>_report.json
"""
import tarfile
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from voiceguard.preprocess import (PREPROCESS_VERSION, audio_stats, fixed_window, load_audio, normalize_rms,
                                   trim_silence)
from voiceguard.splits import ASV_DEV_PARTS, ITW_PARTS, SAA_PARTS, assign_by_speaker

PART = PARAMS["PART"]
LAYERS = [2, 4, 6, 9, 12]
RAW_LAYERS = [2, 4]          # embeddings of the UNPROCESSED first 4 s, for the shortcut ablation (RQ1)
STATS = ["duration_s", "silence_ratio", "rms_dbfs", "peak", "rolloff99_hz", "est_snr_db", "duration_trimmed_s"]
BATCH = 32
import transformers
report = {"part": PART, "dry_run": DRY_RUN, "preprocess_version": PREPROCESS_VERSION, "layers": LAYERS,
          "raw_layers": RAW_LAYERS, "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                                                 "numpy": np.__version__, "pandas": pd.__version__}}


# ---------------------------------------------------------------- manifests
def asv_manifest():
    root = os.path.dirname(find_inputs("ASVspoof2019.LA.cm.train.trn.txt")[0])
    la = os.path.dirname(root)
    files = {"train": "train.trn", "dev": "dev.trl", "eval": "eval.trl"}
    parts = []
    for sp, f in files.items():
        d = pd.read_csv(f"{root}/ASVspoof2019.LA.cm.{f}.txt", sep=" ", header=None,
                        names=["speaker", "utt_id", "_", "attack", "key"])
        d["path"] = f"{la}/ASVspoof2019_LA_{sp}/flac/" + d.utt_id + ".flac"
        d["subset"] = sp
        parts.append(d)
    m = pd.concat(parts, ignore_index=True)
    sex = {}
    for sp in ["dev", "eval"]:
        for g, name in [("F", "female"), ("M", "male")]:
            for line in open(f"{la}/ASVspoof2019_LA_asv_protocols/ASVspoof2019.LA.asv.{sp}.{name}.trn.txt"):
                sex[line.split()[0]] = g
    m["gender"] = m.speaker.map(sex).fillna("unknown")
    m["split"] = m.subset.map({"train": "asv_train", "eval": "asv_eval"})
    dev = m.subset == "dev"
    m.loc[dev, "split"] = assign_by_speaker(m.loc[dev, "speaker"], ASV_DEV_PARTS, strata=m.loc[dev, "gender"]).values
    m["label"] = (m.key == "spoof").astype(int)
    m["source"] = "asvspoof2019"
    return m.drop(columns=["_", "key", "subset"])


def itw_manifest():
    meta_path = [p for p in find_inputs("meta.csv") if "in-the-wild" in p.lower()][0]
    meta = pd.read_csv(meta_path)
    wavs = {os.path.basename(p): p for p in glob.glob(os.path.join(os.path.dirname(meta_path), "**", "*.wav"),
                                                       recursive=True)}
    m = pd.DataFrame({"utt_id": meta["file"], "speaker": meta["speaker"].astype(str),
                      "label": (meta["label"] == "spoof").astype(int), "path": meta["file"].map(wavs)})
    m = m.dropna(subset=["path"])
    m["split"] = assign_by_speaker(m.speaker, ITW_PARTS).values
    for sp, g in m.groupby("split"):
        assert g.label.nunique() == 2, f"{sp} has only one class"
    m["source"] = "itw"
    return m


def saa_manifest():
    csv = find_inputs("speakers_all.csv")[0]
    meta = pd.read_csv(csv)
    meta = meta[meta["file_missing?"].astype(str).str.upper() != "TRUE"]
    mp3 = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(os.path.dirname(csv), "**", "*.mp3"),
                                                          recursive=True)}
    m = pd.DataFrame({"utt_id": "saa_" + meta["filename"].astype(str), "speaker": meta["speakerid"].astype(str),
                      "native_language": meta["native_language"].astype(str).str.lower(),
                      "gender": meta["sex"].replace({"famale": "female"}).map({"female": "F", "male": "M"}),
                      "age": meta["age"], "path": meta["filename"].map(mp3), "label": 0})
    m = m.dropna(subset=["path"])
    m["split"] = assign_by_speaker(m.speaker, SAA_PARTS, strata=m.native_language).values
    m["source"] = "saa"
    return m


def lib_manifest():
    man = find_inputs("lib_manifest.csv")[0]
    root = os.path.dirname(man)
    m = pd.read_csv(man)
    if all(os.path.exists(os.path.join(root, t)) for t in m.tar.unique()):
        for tname in m.tar.unique():
            with tarfile.open(os.path.join(root, tname)) as t:
                t.extractall("/tmp/lib", filter="data")
        m["path"] = "/tmp/lib/" + m.member
    else:  # Kaggle may already have unpacked the archives
        m["path"] = root + "/" + m.member
        assert m.path.map(os.path.exists).all(), "K1 audio not found (neither tar nor unpacked files)"
    m = m.rename(columns={"duration_s": "duration_manifest_s"})
    return m.drop(columns=["tar", "member"])


if PART == "asv":
    M = asv_manifest()
else:
    M = pd.concat([itw_manifest(), saa_manifest(), lib_manifest()], ignore_index=True)
# speaker ids from different corpora can collide (e.g. "84"): prefix them with the corpus
prefix = M.source.map({"asvspoof2019": "asv_", "itw": "itw_", "saa": "saa_"}).fillna("ls_")
M["speaker"] = prefix + M.speaker.astype(str)
if DRY_RUN:
    M = M.groupby(["source", "split", "label"], group_keys=False).apply(lambda g: g.head(24)).reset_index(drop=True)
report["counts"] = M.groupby(["source", "split", "label"]).size().reset_index(name="n").to_dict(orient="records")
report["speakers_per_split"] = M.groupby(["source", "split"]).speaker.nunique().reset_index(name="n").to_dict(orient="records")
log("manifest", len(M), M.groupby(["source", "split"]).size().to_dict())


# ---------------------------------------------------------------- embedding pass
class DS(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            x = load_audio(self.paths[i])
            st = audio_stats(x)
            xt = trim_silence(x)
            st["duration_trimmed_s"] = len(xt) / 16000
            w = fixed_window(normalize_rms(xt))          # == canonical(x)
            raw = fixed_window(x)                          # no trimming, no loudness normalization
            return (torch.from_numpy(w), torch.from_numpy(raw.astype(np.float32)),
                    torch.tensor([st[k] for k in STATS], dtype=torch.float32), True)
        except Exception:
            return torch.zeros(64000), torch.zeros(64000), torch.zeros(len(STATS)), False


from transformers import Wav2Vec2Model

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
w2v = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(dev).eval()
emb = {L: [] for L in LAYERS}
emb_raw = {L: [] for L in RAW_LAYERS}
stats, oks = [], []


def flush(final=False):
    n = sum(len(b) for b in oks)
    meta = M.iloc[:n].copy()
    meta["ok"] = np.concatenate(oks) if oks else []
    st = np.concatenate(stats) if stats else np.zeros((0, len(STATS)))
    for j, k in enumerate(STATS):
        meta[k] = st[:, j]
    meta["preprocess_version"] = PREPROCESS_VERSION
    meta.drop(columns=["path"]).to_csv(os.path.join(OUT_DIR, f"meta_{PART}.csv"), index=False)
    for L in LAYERS:
        np.save(os.path.join(OUT_DIR, f"emb_{PART}_L{L}.npy"), np.concatenate(emb[L]).astype(np.float16))
    for L in RAW_LAYERS:
        np.save(os.path.join(OUT_DIR, f"embraw_{PART}_L{L}.npy"), np.concatenate(emb_raw[L]).astype(np.float16))
    log("flushed", n, "rows", "(final)" if final else "")


dl = DataLoader(DS(M.path), batch_size=BATCH, num_workers=4, pin_memory=True)
with torch.no_grad():
    for bi, (x, xr, st, ok) in enumerate(dl):
        for inp, store, layers in [(x, emb, LAYERS), (xr, emb_raw, RAW_LAYERS)]:
            inp = inp.to(dev, non_blocking=True)
            inp = (inp - inp.mean(1, keepdim=True)) / (inp.std(1, keepdim=True) + 1e-7)
            hs = w2v(inp, output_hidden_states=True).hidden_states   # fp32, same as the CPU service
            for L in layers:
                store[L].append(hs[L].float().mean(1).cpu().numpy().astype(np.float16))
        stats.append(st.numpy())
        oks.append(ok.numpy().astype(bool))
        if bi % 200 == 0:
            log(f"batch {bi}/{len(dl)}")
        if bi % 1000 == 999:
            flush()
flush(final=True)
report["n_ok"] = int(np.concatenate(oks).sum())
report["n_failed"] = int((~np.concatenate(oks)).sum())
report["failed_examples"] = M.loc[~np.concatenate(oks), "path"].head(5).tolist()


# ---------------------------------------------------------------- AASIST on LibriSpeech / TTS (part=other)
if PART == "other":
    try:
        import subprocess
        if not os.path.isdir("/tmp/aasist/models"):
            subprocess.run("git clone -q https://github.com/clovaai/aasist /tmp/aasist", shell=True, check=True)
        sys.path.insert(0, "/tmp/aasist")
        from models.AASIST import Model
        cfg = json.load(open("/tmp/aasist/config/AASIST.conf"))
        am = Model(cfg["model_config"]).to(dev).eval()
        am.load_state_dict(torch.load("/tmp/aasist/models/weights/AASIST.pth", map_location=dev))
        sub = M[M.source.isin(["librispeech_clean", "piper", "kokoro"])]

        class RawDS(Dataset):  # AASIST protocol: raw (untrimmed) first 64,600 samples, repeated if short
            def __len__(self):
                return len(sub)

            def __getitem__(self, i):
                try:
                    x = load_audio(sub.path.iloc[i])
                    n = 64600
                    x = x[:n] if len(x) >= n else np.tile(x, n // max(len(x), 1) + 1)[:n]
                    return torch.from_numpy(x.astype(np.float32)), True
                except Exception:
                    return torch.zeros(64600), False

        out = []
        with torch.no_grad():
            for x, ok in DataLoader(RawDS(), batch_size=32, num_workers=4):
                s = am(x.to(dev))[1][:, 1].float().cpu().numpy()
                out.append(np.where(ok.numpy(), s, np.nan))
        pd.DataFrame({"utt_id": sub.utt_id.values, "aasist_bona_score": np.concatenate(out)}).to_csv(
            os.path.join(OUT_DIR, "aasist_other.csv"), index=False)
        report["aasist_rows"] = len(sub)
    except Exception:
        report["aasist_error"] = traceback.format_exc()[-1500:]

report["runtime_min"] = round((time.time() - T0) / 60, 1)
save_json(f"k2_{PART}_report.json", report)
if report["n_failed"] > 0.01 * len(M):
    raise SystemExit(f"too many failed files: {report['n_failed']}")
log("DONE")
