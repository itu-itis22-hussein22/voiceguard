"""VoiceGuard prediction service: REST API + web demo in one FastAPI app.

  GET  /healthz                    liveness + default model
  GET  /v1/models                  every available model version with its threshold
  POST /v1/predict?model=v2        multipart field "file" (wav/flac/mp3/ogg/webm, max 30 s);
                                   model is optional (default: DEFAULT_MODEL, "v1");
                                   model=all scores the clip with every version
  GET  /ui                         Gradio demo (upload or record, pick a model or compare all)
  GET  /docs                       interactive API docs (Swagger)

Run from the repo root:
  uvicorn app.main:app --app-dir services/api --port 8000
Env: MODELS_ROOT (default <repo>/models), DEFAULT_MODEL (default v1), UNCERTAIN_MARGIN (default 0)
"""
from __future__ import annotations

import os
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse

from .detector import Analysis, Detector

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB is plenty for 30 s of any format


def _pred_json(p) -> dict:
    d = asdict(p)
    d["score"], d["p_spoof"] = round(d["score"], 4), round(d["p_spoof"], 4)
    return d


def create_app(detector: Detector | None = None, with_ui: bool = True) -> FastAPI:
    det = detector or Detector(os.getenv("MODELS_ROOT", str(REPO_ROOT / "models")))
    app = FastAPI(title="VoiceGuard", version="0.1.0",
                  description="Predicts whether a short English speech recording is real or AI-generated.")
    app.state.detector = det
    app.state.started = time.time()

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui" if with_ui else "/docs")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "default_model": det.default_model, "models_loaded": len(det.heads),
                "uptime_s": round(time.time() - app.state.started, 1)}

    @app.get("/v1/models")
    def list_models():
        return {
            "default": det.default_model,
            "encoder": getattr(det.encoder, "name", type(det.encoder).__name__),
            "models": [
                {"model_id": h.model_id, "version": h.version, "threshold": h.threshold,
                 "description": h.description, "trained_on": h.config.get("trained_on"),
                 "acceptance": h.config.get("acceptance")}
                for h in det.heads.values()
            ],
        }

    @app.post("/v1/predict")
    async def predict(file: UploadFile = File(...),
                      model: str | None = Query(None, description='model id, e.g. "v2"; "all" = every model')):
        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        if model is not None and model != "all" and model not in det.heads:
            raise HTTPException(404, f"unknown model {model!r}; available: {list(det.heads)}")
        data = await file.read()
        if not data:
            raise HTTPException(400, "empty upload")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large")
        suffix = Path(file.filename or "").suffix or ".wav"
        # The audio is written to a temp file only to decode it and is deleted immediately:
        # the service does not store uploads (privacy decision in the proposal).
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            try:
                a: Analysis = det.analyze_file(tmp.name, [model] if model else None)
            except ValueError as e:
                raise HTTPException(422, str(e))
        out = {"request_id": request_id}
        if model == "all":
            out["predictions"] = [_pred_json(p) for p in a.predictions]
        else:
            out.update(_pred_json(a.predictions[0]))
        out.update({
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model_latency_ms": round(a.latency_ms, 1),
            "duration_s": round(a.duration_s, 2),
            "audio_stats": {k: round(v, 4) for k, v in a.stats.items()},
        })
        return out

    if with_ui:
        import gradio as gr

        from .ui import build_ui

        app = gr.mount_gradio_app(app, build_ui(det), path="/ui")
    return app


app = create_app() if os.getenv("VOICEGUARD_NO_AUTOLOAD") != "1" else None
