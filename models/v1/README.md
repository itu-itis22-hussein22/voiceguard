# model_v1

Produced by the Kaggle job `voiceguard-k3-experiments` (K3). Load it with the same preprocessing and encoder:

```python
import joblib, json
clf = joblib.load("models/v1/model.joblib")          # StandardScaler + LogisticRegression (scikit-learn 1.6.1)
cfg = json.load(open("models/v1/config.json"))        # encoder, layer, preprocess version, thresholds
# embedding = mean over time of wav2vec2-base hidden state `cfg["layer"]` for voiceguard.preprocess.canonical(audio),
#             after per-clip zero-mean / unit-variance normalization
# score = clf.decision_function(embedding[None])[0]   -> higher = fake (not a probability)
# decision: fake if score >= cfg["thresholds"]["policy_A_1pct_fpr_on_asv_calib"] (or policy B)
```
`metrics.json` holds the E1 results of this model. Use scikit-learn 1.6.x to unpickle.
