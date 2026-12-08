# Contributing

- Work on a branch named after your component, e.g. `data/manifest`, `api/predict`, `monitoring/log`.
- Open a pull request to `main`; one teammate reviews before merging.
- Never commit audio, embeddings, model files or credentials (see `.gitignore`). Large files live on
  Kaggle (datasets / job outputs) or the DVC remote.
- Use `voiceguard.preprocess`, `voiceguard.metrics` and `voiceguard.splits` instead of re-implementing
  them. If you need a change there, open a PR and tell everyone: it changes all results.
- Score convention everywhere: higher = fake; labels 1 = fake, 0 = real.
- Do not use the test splits (`asv_eval`, `itw_test`, `lib_test`, `saa_test`) to choose models,
  layers or thresholds.
- Run `pytest` before opening a PR.
