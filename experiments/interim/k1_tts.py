"""K1 — LibriSpeech splits + TTS generation (Piper on CPU, Kokoro on GPU).

Outputs (OUT_DIR):
  lib_manifest.csv   one row per audio file (real LibriSpeech and generated fakes)
  real_clean.tar, real_other.tar, piper.tar, kokoro.tar   16 kHz FLAC files (tar members = manifest.member)
  k1_report.json
"""
import subprocess
import tarfile
import traceback
import urllib.request
import wave

import numpy as np
import pandas as pd
import soundfile as sf

from voiceguard.splits import (DRIFT_PARTS, KOKORO_SEEN, KOKORO_UNSEEN, LIB_PARTS, PIPER_SEEN,
                               PIPER_UNSEEN, _stable_rank, assign_by_speaker)

MIRROR = "https://openslr.elda.org/resources/12/"   # us.openslr.org has a broken certificate
SUBSETS = ["dev-clean", "test-clean", "dev-other", "test-other"]
CAP_PER_SPEAKER = 25
WORK = "/tmp/k1"
os.makedirs(f"{WORK}/audio", exist_ok=True)
report = {"dry_run": DRY_RUN}


def sh(cmd):
    log("$", cmd[:160])
    return subprocess.run(cmd, shell=True).returncode


def to16k_flac(audio, sr, path):
    import librosa
    a = np.asarray(audio, dtype=np.float32)
    if sr != 16000:
        a = librosa.resample(a, orig_sr=sr, target_sr=16000)
    sf.write(path, a, 16000, format="FLAC", subtype="PCM_16")
    return len(a) / 16000


# ---------------------------------------------------------------- 1. LibriSpeech + splits
for sub in SUBSETS:
    tgz = f"/tmp/{sub}.tgz"
    urllib.request.urlretrieve(MIRROR + sub + ".tar.gz", tgz)
    with tarfile.open(tgz) as t:
        t.extractall("/tmp/ls", filter="data")
    log("downloaded", sub)

gender = {}
for line in open("/tmp/ls/LibriSpeech/SPEAKERS.TXT"):
    p = [x.strip() for x in line.split("|")]
    if not line.startswith(";") and len(p) >= 3:
        gender[p[0]] = p[1]

rows = []
for sub in SUBSETS:
    for tf in glob.glob(f"/tmp/ls/LibriSpeech/{sub}/*/*/*.trans.txt"):
        for line in open(tf):
            utt, text = line.strip().split(" ", 1)
            path = os.path.join(os.path.dirname(tf), utt + ".flac")
            rows.append({"src_utt": utt, "speaker": utt.split("-")[0], "subset": sub, "text": text.capitalize(),
                         "path": path, "duration_s": sf.info(path).duration})
L = pd.DataFrame(rows)
L["gender"] = L.speaker.map(gender)
clean = L[L.subset.str.endswith("clean") & L.duration_s.between(4, 12)].copy()
other = L[L.subset.str.endswith("other") & L.duration_s.between(3, 15)].copy()
clean = (clean.assign(r=_stable_rank(clean.src_utt)).sort_values("r")
         .groupby("speaker").head(CAP_PER_SPEAKER).drop(columns="r"))
clean["split"] = assign_by_speaker(clean.speaker, LIB_PARTS, strata=clean.gender).values
other["split"] = assign_by_speaker(other.speaker, DRIFT_PARTS, strata=other.gender).values
if DRY_RUN:
    def tiny(df):
        keep = df.groupby("split").speaker.apply(lambda s: list(dict.fromkeys(s))[:2]).explode()
        df = df[df.speaker.isin(set(keep))]
        return df.groupby("speaker").head(3)
    clean, other = tiny(clean), tiny(other)
report["clean_counts"] = clean.groupby(["split", "gender"]).size().unstack(fill_value=0).to_dict()
report["clean_speakers"] = clean.groupby("split").speaker.nunique().to_dict()
report["other_counts"] = other.groupby(["split", "gender"]).size().unstack(fill_value=0).to_dict()
log(json.dumps({k: report[k] for k in ["clean_speakers"]}))

manifest = []
for df, src, tarname in [(clean, "librispeech_clean", "real_clean.tar"), (other, "librispeech_other", "real_other.tar")]:
    with tarfile.open(os.path.join(OUT_DIR, tarname), "w") as t:
        for r in df.itertuples():
            member = f"{tarname[:-4]}/{r.src_utt}.flac"
            t.add(r.path, arcname=member)
            manifest.append({"utt_id": r.src_utt, "tar": tarname, "member": member, "source": src, "split": r.split,
                             "label": 0, "generator": "", "voice": "", "voice_seen": "", "speaker": r.speaker,
                             "gender": r.gender, "src_utt": r.src_utt, "text": r.text, "duration_s": r.duration_s})
pd.DataFrame(manifest).to_csv(os.path.join(OUT_DIR, "lib_manifest.csv"), index=False)

# ---------------------------------------------------------------- 2. TTS jobs
jobs = []
rank = dict(zip(clean.src_utt, _stable_rank(clean.src_utt)))
for r in clean.itertuples():
    k = int(rank[r.src_utt])
    jobs.append(("piper", PIPER_SEEN[k % len(PIPER_SEEN)], True, r))
    jobs.append(("kokoro", KOKORO_SEEN[k % len(KOKORO_SEEN)], True, r))
    if r.split == "lib_test":
        jobs.append(("piper", PIPER_UNSEEN[k % len(PIPER_UNSEEN)], False, r))
        jobs.append(("kokoro", KOKORO_UNSEEN[k % len(KOKORO_UNSEEN)], False, r))
report["tts_jobs"] = len(jobs)
fails = {"piper": [], "kokoro": []}
done = []  # (generator, voice, seen, row, path, duration, seconds)

# Piper (CPU, Python of the Kaggle image)
t0 = time.time()
try:
    sh(f"{sys.executable} -m pip install -q piper-tts")
    from piper import PiperVoice
    os.makedirs("/tmp/pv", exist_ok=True)
    voices = {}
    for v in PIPER_SEEN + PIPER_UNSEEN:
        subprocess.run([sys.executable, "-m", "piper.download_voices", v], cwd="/tmp/pv", check=False)
        voices[v] = PiperVoice.load(f"/tmp/pv/{v}.onnx")
    os.makedirs(f"{WORK}/audio/piper", exist_ok=True)
    for gen, v, seen, r in [j for j in jobs if j[0] == "piper"]:
        try:
            s = time.time()
            with wave.open("/tmp/p.wav", "wb") as w:
                voices[v].synthesize_wav(r.text, w)
            a, sr = sf.read("/tmp/p.wav", dtype="float32")
            out = f"{WORK}/audio/piper/{v}_{r.src_utt}.flac"
            done.append((gen, v, seen, r, out, to16k_flac(a, sr, out), time.time() - s))
        except Exception:
            fails["piper"].append((v, r.src_utt, traceback.format_exc()[-300:]))
except Exception:
    report["piper_fatal"] = traceback.format_exc()[-1500:]
report["piper_minutes"] = round((time.time() - t0) / 60, 1)
log("piper done", sum(d[0] == "piper" for d in done), "fails", len(fails["piper"]))

# Kokoro (GPU, needs Python <= 3.12 -> separate uv environment, tested in feasibility F4)
t0 = time.time()
try:
    rc = sh(f"{sys.executable} -m pip install -q uv && uv venv -q -p 3.12 /tmp/kenv && uv pip install -q "
            "--python /tmp/kenv/bin/python 'kokoro>=0.9.4' soundfile 'misaki[en]' pandas "
            "'en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/"
            "en_core_web_sm-3.8.0-py3-none-any.whl'")
    kjobs = [j for j in jobs if j[0] == "kokoro"]
    pd.DataFrame({"i": range(len(kjobs)), "text": [j[3].text for j in kjobs], "voice": [j[1] for j in kjobs]}
                 ).to_csv("/tmp/k_jobs.csv", index=False)
    os.makedirs("/tmp/kraw", exist_ok=True)
    open("/tmp/k_run.py", "w").write(r'''
import json, time, traceback, numpy as np, pandas as pd, soundfile as sf
from kokoro import KPipeline
J = pd.read_csv("/tmp/k_jobs.csv")
import torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("kokoro device", dev, flush=True)
pipes = {"a": KPipeline(lang_code="a", device=dev), "b": KPipeline(lang_code="b", device=dev)}
meta = []
for r in J.itertuples():
    try:
        s = time.time()
        a = np.concatenate([np.asarray(x) for _, _, x in pipes[r.voice[0]](r.text, voice=r.voice)])
        sf.write(f"/tmp/kraw/{r.i}.wav", a, 24000)
        meta.append({"i": r.i, "ok": True, "secs": time.time() - s})
    except Exception:
        meta.append({"i": r.i, "ok": False, "err": traceback.format_exc()[-300:]})
json.dump(meta, open("/tmp/kraw/meta.json", "w"))
''')
    res = subprocess.run(["/tmp/kenv/bin/python", "/tmp/k_run.py"], capture_output=True, text=True)
    if res.returncode != 0:
        report["kokoro_stderr"] = res.stderr[-1500:]
    os.makedirs(f"{WORK}/audio/kokoro", exist_ok=True)
    for m in json.load(open("/tmp/kraw/meta.json")):
        gen, v, seen, r = kjobs[m["i"]]
        if not m["ok"]:
            fails["kokoro"].append((v, r.src_utt, m["err"]))
            continue
        a, sr = sf.read(f"/tmp/kraw/{m['i']}.wav", dtype="float32")
        out = f"{WORK}/audio/kokoro/{v}_{r.src_utt}.flac"
        done.append((gen, v, seen, r, out, to16k_flac(a, sr, out), m["secs"]))
except Exception:
    report["kokoro_fatal"] = traceback.format_exc()[-1500:]
report["kokoro_minutes"] = round((time.time() - t0) / 60, 1)
log("kokoro done", sum(d[0] == "kokoro" for d in done), "fails", len(fails["kokoro"]))

# ---------------------------------------------------------------- 3. pack + manifest
for gen in ["piper", "kokoro"]:
    with tarfile.open(os.path.join(OUT_DIR, f"{gen}.tar"), "w") as t:
        for g, v, seen, r, path, dur, secs in [d for d in done if d[0] == gen]:
            member = f"{gen}/{os.path.basename(path)}"
            t.add(path, arcname=member)
            manifest.append({"utt_id": f"{gen}_{v}_{r.src_utt}", "tar": f"{gen}.tar", "member": member,
                             "source": gen, "split": r.split, "label": 1, "generator": gen, "voice": v,
                             "voice_seen": bool(seen), "speaker": r.speaker, "gender": r.gender,
                             "src_utt": r.src_utt, "text": r.text, "duration_s": dur, "gen_seconds": secs})
M = pd.DataFrame(manifest)
M.to_csv(os.path.join(OUT_DIR, "lib_manifest.csv"), index=False)
report["counts"] = M.groupby(["source", "split"]).size().unstack(fill_value=0).to_dict()
report["fails"] = {k: len(v) for k, v in fails.items()}
report["fail_examples"] = {k: v[:3] for k, v in fails.items()}
report["runtime_min"] = round((time.time() - T0) / 60, 1)
save_json("k1_report.json", report)
expected = {"piper": sum(j[0] == "piper" for j in jobs), "kokoro": sum(j[0] == "kokoro" for j in jobs)}
for g in expected:
    got = int((M.source == g).sum())
    if got < 0.95 * expected[g]:
        raise SystemExit(f"{g}: only {got}/{expected[g]} files generated — see k1_report.json")
log("DONE")
