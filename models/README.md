# Model versions

All models share the same pipeline and differ only in their training data:
canonical preprocessing `pp-1.0` → frozen `facebook/wav2vec2-base`, layer 4, mean-pooled →
`StandardScaler` + `LogisticRegression(C=0.1, class_weight="balanced")`. Score = `decision_function`,
**higher = fake**; decide "fake" if score ≥ the model's own threshold in its `config.json`
(always use the threshold of the same model). Loading: see [`v1/README.md`](v1/README.md). scikit-learn 1.6.x.

Each folder has `model.joblib`, `config.json` (training data, thresholds) and, where available, `metrics.json`.
Git is only a convenient copy for the course; the MLflow registry is meant to be the source of truth for
which version is in production.

| Model | Training data (on top of ASVspoof 2019 LA train, 25,380) | Threshold (policy A) | ASVspoof EER | In-the-Wild EER | Piper seen / unseen EER | Kokoro seen / unseen EER | Status | Produced by |
|---|---|---|---|---|---|---|---|---|
| [`v1`](v1) | – | 5.90 | 8.1 | 25.8 | 46.2 / 59.2 | 57.4 / 47.1 | **in use** (champion) | K3 |
| [`ablations/e3_piper_k150`](ablations/e3_piper_k150) | 150 Piper fakes + 150 real LibriSpeech | 6.42 | 7.8 | 20.7 | 11.3 / 37.6 | 28.8 / 29.2 | ablation (model used in E4) | K7 (= E3 run, seed 0) |
| [`ablations/e3_piper_k472`](ablations/e3_piper_k472) | 472 Piper fakes + 472 real | 6.85 | 7.8 | 20.8 | 4.0 / 30.3 | 20.4 / 22.7 | ablation | K7 (= E3) |
| [`ablations/e3_kokoro_k472`](ablations/e3_kokoro_k472) | 472 Kokoro fakes + 472 real | 7.78 | 8.8 | 23.4 | 15.1 / 30.5 | 6.1 / 21.9 | ablation | K7 (= E3) |
| [`v2`](v2) | 472 Piper + 472 Kokoro fakes + 472 real | 7.92 | 8.3 | 21.6 | 5.0 / 25.8 | 5.7 / 16.4 | **candidate** (passed R1–R4, not approved) | K5 (E3b) |
| [`v3`](v3) | v2's data + 80% of Speech Accent Archive speakers (real) | 8.51 | 9.5* | 20.9* | 2.6 / 16.4* | 2.6 / 9.5* | ablation (accent mitigation, fold 0) | K6 (E4b) |

\* v3: mean over its 5 cross-validation folds.

Notes:
- Seen voices were used in training; unseen voices appear only in the test set.
- The threshold rises as more real speech is added (5.90 → 8.51), so later models raise far fewer false alarms but also catch fewer fakes at the threshold (In-the-Wild fakes caught: v1 65%, v2 34%, v3 7%). See `results/interim/README.md` (E3, E3b, E4b) before choosing a model.
- Every model can be rebuilt from the embeddings with the job named in the last column (`experiments/interim/`).
