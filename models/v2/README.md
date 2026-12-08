# model_v2 (candidate)

Produced by the Kaggle job `voiceguard-k5-combined` (K5, experiment E3b). Same encoder, layer, preprocessing
and classifier as [`models/v1`](../v1); the only difference is the training data:
ASVspoof 2019 LA train + 944 TTS fakes (472 Piper + 472 Kokoro, seen voices only) + 472 real LibriSpeech
recordings from `lib_adapt`. It passed acceptance rules R1–R4 on the validation splits; it is a **candidate**
until the team approves promotion.

Loading and scoring work exactly as for v1 (see `models/v1/README.md`); use the thresholds in this folder's
`config.json` (policy A = policy B = 7.92), not v1's. `metrics.json` holds its test results with 95% CIs.
Use scikit-learn 1.6.x to unpickle.
