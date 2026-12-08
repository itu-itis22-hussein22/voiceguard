# services/api – prediction service + web demo (S1)

One FastAPI app that serves **every trained model version** (`models/v1`, `v2`, `v3`, `ablations/*`)
and a Gradio web demo. All versions share one frozen `facebook/wav2vec2-base` encoder (layer 4) and
differ only in the small classifier head, so a clip is encoded once and any head scores it in ~1 ms.

| Endpoint | What |
|---|---|
| `GET /healthz` | liveness, default model, number of models loaded |
| `GET /v1/models` | all versions with threshold, description, training data, acceptance result |
| `POST /v1/predict?model=v2` | multipart field `file` (wav/flac/mp3/ogg/webm, ≤ 30 s). `model` is optional (default `v1`); `model=all` scores with every version |
| `GET /ui` | web demo: upload or record, pick a version or "Compare all versions" |
| `GET /docs` | Swagger UI (try the API in the browser) |

Response of `/v1/predict` (single model):
```json
{"request_id": "…", "model_id": "v1", "model_version": "v1", "score": -3.21, "p_spoof": 0.0388,
 "decision": "real", "threshold": 5.90, "threshold_low": 5.90,
 "latency_ms": 281.0, "model_latency_ms": 276.0, "duration_s": 3.0, "audio_stats": {…}}
```
- `score` = `decision_function`, **higher = fake**; `decision` = `fake` if `score ≥ threshold`, where the
  threshold is **that model's own** policy-A threshold from its `config.json` (as `models/README.md` requires).
- `p_spoof` = sigmoid(score). It is **not** a calibrated probability.
- With `UNCERTAIN_MARGIN=m`, scores in `[threshold − m, threshold)` return `uncertain` (review band). Default 0.
- Uploads are decoded from a temporary file that is deleted immediately; no audio is stored.

## Run locally (no Docker)
From the repo root, Python 3.10–3.12:
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r services/api/requirements.txt && pip install -e .
uvicorn app.main:app --app-dir services/api --port 8000
```
Open http://localhost:8000 (demo) or http://localhost:8000/docs (API).
The first start downloads wav2vec2-base from Hugging Face (~360 MB, cached afterwards).
`ffmpeg` must be installed for mp3/webm uploads (wav/flac work without it).

## Run with Docker
```bash
docker compose up --build                 # default model v1
DEFAULT_MODEL=v2 docker compose up        # make v2 the default; set back to v1 = rollback
```
The image bakes in the encoder, so the container starts without internet.

## Test
```bash
pytest services/api/tests                                     # stub encoder, no download
curl -F "file=@clip.wav" "localhost:8000/v1/predict?model=all"
python services/api/scripts/load_test.py -n 50 -c 1           # median / p95 latency for the report
python services/api/scripts/load_test.py -n 200 -c 4          # throughput under concurrency
```

## Env variables
| Variable | Default | |
|---|---|---|
| `MODELS_ROOT` | `<repo>/models` | folder scanned for `*/config.json` + `model.joblib` |
| `DEFAULT_MODEL` | `v1` | model used when the request has no `model` |
| `UNCERTAIN_MARGIN` | `0` | width of the "uncertain" band below each threshold |
| `TORCH_THREADS` | all cores | CPU threads for the encoder |
| `VOICEGUARD_RANDOM_ENCODER` | – | `1` = random-weight encoder (offline smoke tests only; predictions are meaningless) |

## Not done yet (other work packages)
- Prediction log (SQLite), `/metrics`, `POST /v1/feedback` – M1 (Furkan). The natural hook is the end of
  `predict()` in `app/main.py`, where `request_id`, scores, latency and `audio_stats` are all available.
- MLflow registry instead of scanning `models/`; promotion/rollback beyond switching `DEFAULT_MODEL`.
