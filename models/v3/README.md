# model_v3 (accent ablation, not a promotion candidate yet)

Produced by the Kaggle job `voiceguard-k6-accent` (K6, experiment E4b). Same encoder, layer, preprocessing and
classifier as v1/v2. Training data: v2's data (ASVspoof 2019 LA train + 944 Piper/Kokoro fakes + 472 real
LibriSpeech) **plus 80% of the Speech Accent Archive speakers** (real). This file is the fold-0 model
(fold 0 of the accent speakers held out, see `results/interim/k6/scores_saa_oof.csv.gz` for fold membership).

Use the thresholds in `config.json` (≈ 8.5). Results and caveats: E4b in `results/interim/README.md`.
In short, it removes the accent gap but catches far fewer fakes at its threshold, so it is an ablation, not
a model to deploy as is.
