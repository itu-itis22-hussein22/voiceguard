# Architecture and interfaces

The system is a loop of five components. Each one has an owner; they talk to each other only
through the interfaces below, so everyone can work in parallel.

```
 Data pipeline ──► Training ──► Prediction service ──► Monitoring
 (Ayah)            (Sude)       (Oguzhan)               (Furkan)
      ▲                                                    │
      └──────────── Retraining + safe promotion ◄──────────┘
                    (Furkan: loop, Sude: training code)
```

## Interfaces

| Interface | Format |
|---|---|
| **Audio** | `voiceguard.preprocess.canonical`: 16 kHz mono, leading/trailing silence trimmed (`top_db=40`), RMS −23 dBFS, first 4 s (shorter clips repeated). Version string `pp-1.0`. Training and the API import the same function. |
| **Data manifest** | One row per file (CSV/Parquet): `utt_id, path, source, split, label` (1 = fake, 0 = real), `generator, voice, speaker, gender, native_language, duration_s, silence_ratio, rms_dbfs, rolloff99_hz, est_snr_db, preprocess_version`. Splits come from `voiceguard.splits`. |
| **Model artifact** | Folder `model_v1/`: `model.joblib` (scikit-learn pipeline: scaler + classifier), `config.json` (encoder name, layer, preprocess version, thresholds for each policy, score convention, training data version), `metrics.json`. Registered in MLflow as `voiceguard-detector`. |
| **Score** | `p_spoof`: higher = fake. Until calibration is evaluated it is a score, not a probability. Decision: `fake` if `p_spoof >= threshold`, `real` if below `threshold_low`, otherwise `uncertain`. |
| **API** | `POST /v1/predict` (audio file, max 30 s) → `{request_id, model_version, p_spoof, decision, latency_ms}`; `GET /healthz`; `GET /metrics` (Prometheus); `POST /v1/feedback` `{request_id, user_label}`. |
| **Prediction log** | One row per request: `request_id, ts, model_version, p_spoof, decision, latency_ms`, audio statistics, embedding (deleted after a fixed period). No raw audio unless the user explicitly consents. |

## Design decisions (short log)

| Decision | Why |
|---|---|
| Frozen wav2vec 2.0 + logistic regression | Works without a GPU; retraining takes seconds, so the update loop can run often. |
| Canonical preprocessing | Silence and loudness alone separate real/fake with AUC 0.92 on ASVspoof (shortcut). |
| Thresholds reported under three policies | A good EER does not mean a good deployed threshold; the 1% false-alarm target can break under drift. |
| Drift alarm → review, not automatic retraining | Label-free signals also fire for harmless changes (new users, new microphones). |
| Pre-registered acceptance rules on validation splits | Prevents choosing models on test data and catches poisoned feedback. |
