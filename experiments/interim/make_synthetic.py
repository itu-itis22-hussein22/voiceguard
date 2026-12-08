"""Synthetic stand-in for the K2 outputs, used to run K3 and K4 locally before pushing to Kaggle.

It mimics the real file names, columns and splits, with random embeddings in which fakes, generators
and domains are shifted, so every code path (layer choice, thresholds, adaptation, fairness, drift)
is exercised. The numbers it produces mean nothing.

  python experiments/interim/make_synthetic.py OUTDIR
"""
import os
import sys

import numpy as np
import pandas as pd

LAYERS = [2, 4, 6, 9, 12]
DIM = 64
rng = np.random.default_rng(0)
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
DIRS = {"fake": rng.normal(size=DIM), "itw": rng.normal(size=DIM), "lib": rng.normal(size=DIM),
        "saa": rng.normal(size=DIM), "piper": rng.normal(size=DIM), "kokoro": rng.normal(size=DIM),
        "accent": rng.normal(size=DIM)}


def emb(n, shifts):
    base = rng.normal(size=(n, DIM))
    out_ = {}
    for L in LAYERS:
        strength = 1.0 if L == 4 else 0.5
        e = base.copy()
        for name, amount in shifts:
            e += strength * amount * DIRS[name]
        out_[L] = (e + 0.3 * rng.normal(size=e.shape)).astype(np.float16)
    return out_


def stats(n, snr=30.0):
    return pd.DataFrame({"duration_s": rng.uniform(2, 8, n), "silence_ratio": rng.uniform(0, .4, n),
                         "rms_dbfs": rng.normal(-25, 3, n), "peak": rng.uniform(.2, 1, n),
                         "rolloff99_hz": rng.normal(6000, 800, n), "est_snr_db": rng.normal(snr, 5, n),
                         "duration_trimmed_s": rng.uniform(1.5, 7, n)})


def block(n, split, label, source, shifts, speakers, **extra):
    d = pd.DataFrame({"split": split, "label": label, "source": source,
                      "speaker": [f"{source}_{split}_{i % speakers}" for i in range(n)]})
    for k, v in extra.items():
        d[k] = v
    return d, emb(n, shifts), stats(n)


def write(part, blocks):
    metas, embs = [], {L: [] for L in LAYERS}
    for d, e, st in blocks:
        metas.append(pd.concat([d.reset_index(drop=True), st], axis=1))
        for L in LAYERS:
            embs[L].append(e[L])
    m = pd.concat(metas, ignore_index=True)
    m["utt_id"] = [f"{part}_{i}" for i in range(len(m))]
    m["ok"] = True
    m["preprocess_version"] = "pp-1.0"
    m.loc[m.sample(3, random_state=0).index, "ok"] = False        # a few failed files, as in real runs
    m.to_csv(f"{out}/meta_{part}.csv", index=False)
    for L in LAYERS:
        np.save(f"{out}/emb_{part}_L{L}.npy", np.vstack(embs[L]))
    for L in [2, 4]:  # "raw" embeddings: same signal plus a silence-like shortcut aligned with the label
        raw = np.vstack(embs[L]).astype(float) + np.outer(m.label.values, DIRS["fake"]) * 0.5
        np.save(f"{out}/embraw_{part}_L{L}.npy", raw.astype(np.float16))
    return m


asv = []
for split, n in [("asv_train", 2000), ("asv_calib", 700), ("asv_val", 700), ("asv_eval", 2000)]:
    for lab in [0, 1]:
        k = n // 8 if lab == 0 else n - n // 8
        d, e, st = block(k, split, lab, "asvspoof2019", [("fake", 2.0 * lab)], 10,
                         attack=("-" if lab == 0 else "A07"), gender=rng.choice(["F", "M"], k))
        asv.append((d, e, st))
ma = write("asv", asv)

oth = []
for split in ["itw_stream", "itw_test"]:
    for lab in [0, 1]:
        oth.append(block(500, split, lab, "itw", [("itw", 1.5), ("fake", 0.6 * lab)], 20))
for split in ["saa_val", "saa_test"]:
    nat = rng.choice(["english", "turkish", "spanish", "arabic"], 300, p=[.4, .2, .2, .2])
    d, e, st = block(300, split, 0, "saa", [("saa", 1.5)], 300, native_language=nat,
                     gender=rng.choice(["F", "M"], 300))
    for L in LAYERS:
        e[L] = (e[L].astype(float) + np.outer(nat != "english", DIRS["accent"]) * 0.8).astype(np.float16)
    oth.append((d, e, st))
for split, n in [("lib_ref", 120), ("lib_adapt", 600), ("lib_calib", 150), ("lib_val", 150), ("lib_test", 300)]:
    oth.append(block(n, split, 0, "librispeech_clean", [("lib", 1.5)], 10, gender=rng.choice(["F", "M"], n)))
    for gen in ["piper", "kokoro"]:
        for seen in ([True, False] if split == "lib_test" else [True]):
            oth.append(block(n, split, 1, gen, [("lib", 1.5), (gen, 2.0), ("fake", 0.3)], 10,
                             generator=gen, voice=f"{gen}_{'s' if seen else 'u'}", voice_seen=seen,
                             gender=rng.choice(["F", "M"], n)))
for split, n in [("drift_ref", 1300), ("drift_live", 2600)]:
    oth.append(block(n, split, 0, "librispeech_other", [("lib", 1.6)], 30, gender=rng.choice(["F", "M"], n)))
mo = write("other", oth)

# feasibility-style AASIST scores (higher = real) for ASVspoof + ITW, and K2b scores for LibriSpeech/TTS
f1 = pd.concat([ma.assign(set=ma.split), mo[mo.source == "itw"].assign(set="itw")])
f1 = pd.DataFrame({"set": f1.set, "utt": f1.utt_id, "speaker": f1.speaker, "attack": f1.get("attack"),
                   "key": np.where(f1.label == 1, "spoof", "bonafide"),
                   "AASIST_raw": -2 * f1.label + rng.normal(size=len(f1)),
                   "AASIST-L_raw": -2 * f1.label + rng.normal(size=len(f1)),
                   "AASIST_trim": -1 * f1.label + rng.normal(size=len(f1))})
f1.to_csv(f"{out}/aasist_scores.csv", index=False)
lib = mo[mo.source.isin(["librispeech_clean", "piper", "kokoro"])]
pd.DataFrame({"utt_id": lib.utt_id, "aasist_bona_score": -0.5 * lib.label + rng.normal(size=len(lib))}).to_csv(
    f"{out}/aasist_other.csv", index=False)
print("synthetic inputs written to", out, "rows:", len(ma), len(mo))
