"""F4: generate paired fake speech (same LibriSpeech test-clean sentences) with Piper and Kokoro stock voices."""
import os, sys, glob, json, time, wave, subprocess, tarfile, urllib.request, traceback
import numpy as np, pandas as pd, soundfile as sf, librosa
T0 = time.time(); OUT = "/kaggle/working"; N = 300
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
def sh(c): log("$", c); return subprocess.run(c, shell=True)
sh("apt-get -qq update >/dev/null && apt-get -qq install -y espeak-ng >/dev/null")
sh(f"{sys.executable} -m pip install -q piper-tts")
# Kokoro needs Python <3.13; Kaggle has 3.13 -> separate uv env with Python 3.12
sh(f"{sys.executable} -m pip install -q uv && uv venv -q -p 3.12 /tmp/kenv && uv pip install -q --python /tmp/kenv/bin/python 'kokoro>=0.9.4' soundfile 'misaki[en]' pandas 'en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'")

# ---- sentences: LibriSpeech test-clean, 4-12 s, gender-balanced ----
urllib.request.urlretrieve("https://openslr.elda.org/resources/12/test-clean.tar.gz", "/tmp/tc.tgz")
with tarfile.open("/tmp/tc.tgz") as t: t.extractall("/tmp/ls", filter="data")
spk = {}
for line in open("/tmp/ls/LibriSpeech/SPEAKERS.TXT"):
    p = [x.strip() for x in line.split("|")]
    if not line.startswith(";") and len(p) >= 3: spk[p[0]] = p[1]
rows = []
for tf in glob.glob("/tmp/ls/LibriSpeech/test-clean/*/*/*.trans.txt"):
    for line in open(tf):
        u, txt = line.strip().split(" ", 1)
        path = f"{os.path.dirname(tf)}/{u}.flac"
        rows.append({"src_utt": u, "speaker": u.split("-")[0], "gender": spk.get(u.split("-")[0]), "text": txt.capitalize(), "path": path})
L = pd.DataFrame(rows); L["dur"] = [sf.info(p).duration for p in L.path]
L = L[(L.dur >= 4) & (L.dur <= 12)]
L = pd.concat([g.sample(N // 2, random_state=0) for _, g in L.groupby("gender")]).sample(frac=1, random_state=0).reset_index(drop=True)
log("selected", len(L), L.gender.value_counts().to_dict())

man = []
os.makedirs(f"{OUT}/audio/real", exist_ok=True)
for i, r in L.iterrows():
    x, sr = sf.read(r.path, dtype="float32")
    fn = f"real/{r.src_utt}.flac"; sf.write(f"{OUT}/audio/{fn}", x, 16000)
    man.append({"file": fn, "label": "bonafide", "generator": "librispeech", "voice": r.speaker, "gender": r.gender,
                "src_utt": r.src_utt, "text": r.text, "native_sr": sr, "dur": len(x) / sr, "gen_seconds": None})

def save(gen, voice, i, audio, sr, secs):
    r = L.iloc[i]; y = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else audio
    fn = f"{gen}/{r.src_utt}.flac"; sf.write(f"{OUT}/audio/{fn}", y, 16000)
    man.append({"file": fn, "label": "spoof", "generator": gen, "voice": voice, "gender": None, "src_utt": r.src_utt,
                "text": r.text, "native_sr": sr, "dur": len(y) / 16000, "gen_seconds": secs})

report = {}
# ---- Piper (stock voices, CPU onnxruntime) ----
try:
    os.makedirs(f"{OUT}/audio/piper", exist_ok=True); os.makedirs("/tmp/pv", exist_ok=True)
    pv = ["en_US-lessac-medium", "en_US-ryan-high", "en_US-amy-medium", "en_GB-alan-medium", "en_GB-jenny_dioco-medium"]
    from piper import PiperVoice
    voices = {}
    for v in pv:
        subprocess.run([sys.executable, "-m", "piper.download_voices", v], cwd="/tmp/pv")
        voices[v] = PiperVoice.load(f"/tmp/pv/{v}.onnx")
    t = time.time()
    for i in range(len(L)):
        v = pv[i % len(pv)]; s = time.time()
        with wave.open("/tmp/p.wav", "wb") as w: voices[v].synthesize_wav(L.text[i], w)
        a, sr = sf.read("/tmp/p.wav", dtype="float32"); save("piper", v, i, a, sr, time.time() - s)
    report["piper"] = {"ok": True, "n": len(L), "total_s": round(time.time() - t, 1), "device": "cpu"}
except Exception:
    report["piper"] = {"ok": False, "error": traceback.format_exc()[-1500:]}
log("piper", report["piper"])

# ---- Kokoro-82M (Apache-2.0, stock voices, GPU) - runs in the py3.12 env ----
try:
    os.makedirs("/tmp/kraw", exist_ok=True)
    L[["text"]].to_csv("/tmp/k_texts.csv", index=False)
    open("/tmp/k_run.py", "w").write(r"""
import time, json, numpy as np, pandas as pd, soundfile as sf
from kokoro import KPipeline
T = pd.read_csv('/tmp/k_texts.csv').text.tolist()
pipes = {'a': KPipeline(lang_code='a', device='cuda'), 'b': KPipeline(lang_code='b', device='cuda')}
kv = ['af_heart', 'af_bella', 'am_michael', 'am_fenrir', 'bf_emma', 'bm_george']
meta = []
for i, t in enumerate(T):
    v = kv[i % len(kv)]; s = time.time()
    a = np.concatenate([np.asarray(audio) for _, _, audio in pipes[v[0]](t, voice=v)])
    sf.write(f'/tmp/kraw/{i}.wav', a, 24000); meta.append({'i': i, 'voice': v, 'secs': time.time() - s})
json.dump(meta, open('/tmp/kraw/meta.json', 'w'))
""")
    t = time.time()
    r = subprocess.run(["/tmp/kenv/bin/python", "/tmp/k_run.py"], capture_output=True, text=True)
    log("kokoro stderr tail:", r.stderr[-1500:])
    os.makedirs(f"{OUT}/audio/kokoro", exist_ok=True)
    for m in json.load(open("/tmp/kraw/meta.json")):
        a, sr = sf.read(f"/tmp/kraw/{m['i']}.wav", dtype="float32"); save("kokoro", m["voice"], m["i"], a, sr, m["secs"])
    report["kokoro"] = {"ok": True, "n": len(L), "total_s": round(time.time() - t, 1), "device": "cuda"}
except Exception:
    report["kokoro"] = {"ok": False, "error": traceback.format_exc()[-1500:]}
log("kokoro", report["kokoro"])

M = pd.DataFrame(man); M.to_csv(f"{OUT}/audio/manifest.csv", index=False)
report["counts"] = M.groupby(["generator"]).size().to_dict()
report["median_dur"] = M.groupby("generator").dur.median().round(2).to_dict()
report["sec_per_sample"] = pd.to_numeric(M.gen_seconds, errors="coerce").groupby(M.generator).median().round(3).dropna().to_dict()
report["est_minutes_for_1000"] = {g: round(v * 1000 / 60, 1) for g, v in report["sec_per_sample"].items()}
report["runtime_s"] = round(time.time() - T0)
json.dump(report, open(f"{OUT}/f4_report.json", "w"), indent=1)
log(json.dumps(report, indent=1)); log("DONE")
