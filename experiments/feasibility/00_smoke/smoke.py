import os, subprocess, json, glob
out = {}
out["gpu"] = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
try:
    import urllib.request; urllib.request.urlopen("https://huggingface.co", timeout=10); out["internet"] = True
except Exception as e:
    out["internet"] = repr(e)
out["inputs"] = {}
for root in sorted(glob.glob("/kaggle/input/*")):
    out["inputs"][root] = sorted(os.listdir(root))[:10]
for p in glob.glob("/kaggle/input/*/*"):
    out["inputs"][p] = sorted(os.listdir(p))[:10] if os.path.isdir(p) else "file"
import torch, torchaudio
out["torch"] = torch.__version__; out["torchaudio"] = torchaudio.__version__
out["ffmpeg"] = subprocess.run("ffmpeg -version | head -1", shell=True, capture_output=True, text=True).stdout.strip()
out["disk"] = subprocess.run("df -h /kaggle/working | tail -1", shell=True, capture_output=True, text=True).stdout.strip()
print(json.dumps(out, indent=1))
json.dump(out, open("/kaggle/working/smoke.json", "w"), indent=1)
