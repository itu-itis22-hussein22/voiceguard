"""Latency / throughput test for a running VoiceGuard service.

    python services/api/scripts/load_test.py --url http://localhost:8000 -n 50 -c 1
    python services/api/scripts/load_test.py --url http://localhost:8000 -n 200 -c 4 --file my.wav

Sends n requests of 4-s audio (a synthetic tone-like clip unless --file is given) with c concurrent
clients and prints median / p95 latency and throughput. Needs only `httpx` and `numpy` + `soundfile`.
"""
import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import soundfile as sf


def synthetic_clip(seconds=4.0, sr=16_000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    x = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (180, 360, 720)) * (1 + np.sin(2 * np.pi * 4 * t))
    x = x + 0.01 * rng.standard_normal(len(t))
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("-n", type=int, default=50, help="number of requests")
    ap.add_argument("-c", type=int, default=1, help="concurrent clients")
    ap.add_argument("--file", help="audio file to send instead of the synthetic 4-s clip")
    ap.add_argument("--warmup", type=int, default=3)
    a = ap.parse_args()

    data = open(a.file, "rb").read() if a.file else synthetic_clip()
    client = httpx.Client(base_url=a.url, timeout=120)
    print("health:", client.get("/healthz").json())

    def one(_):
        t0 = time.perf_counter()
        r = client.post("/v1/predict", files={"file": ("clip.wav", data, "audio/wav")})
        r.raise_for_status()
        return (time.perf_counter() - t0) * 1000, r.json()["model_latency_ms"]

    for _ in range(a.warmup):
        one(0)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.c) as ex:
        res = list(ex.map(one, range(a.n)))
    wall = time.perf_counter() - t0
    e2e = np.array([r[0] for r in res])
    model = np.array([r[1] for r in res])
    out = {
        "requests": a.n, "concurrency": a.c,
        "end_to_end_ms": {"median": round(float(np.median(e2e)), 1), "p95": round(float(np.percentile(e2e, 95)), 1)},
        "model_ms": {"median": round(float(np.median(model)), 1), "p95": round(float(np.percentile(model, 95)), 1)},
        "throughput_rps": round(a.n / wall, 2),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
