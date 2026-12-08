# Interim results (progress report)

All four Kaggle jobs finished on 8 December 2026 without errors. The protocol (splits, thresholds,
acceptance rules) was fixed in [`docs/INTERIM_PLAN.md`](../../docs/INTERIM_PLAN.md) before the runs; test
splits were never used for any choice.

| Job | What it did | Output here |
|---|---|---|
| K1 | 1,904 real LibriSpeech sentences (80 speakers), 4,493 real drift-traffic recordings, 4,760 TTS fakes (Piper + Kokoro, seen and unseen voices), 0 failures | `k1/k1_report.json`, `k1/lib_manifest.csv` |
| K2 | Embeddings + audio statistics for all 166,535 files (ASVspoof, In-the-Wild, Speech Accent Archive, LibriSpeech, TTS), 0 failures; AASIST scores for LibriSpeech/TTS | `k2/*.json` (embeddings stay on Kaggle) |
| K3 | E1, E3, E4, `model_v1`, MLflow tracking (63 runs) | `k3/` and [`models/v1/`](../../models/v1) |
| K4 | E2 drift experiment | `k4/` |
| K5 | E3b: adaptation with Piper and Kokoro together, candidate `model_v2` (3.5 min, CPU) | `k5/` and [`models/v2/`](../../models/v2) |
| K7 | Export of the E3 Piper-only / Kokoro-only models (no new experiment) | `k7/` and [`models/ablations/`](../../models/ablations) |
| K6 | E4b: accent mitigation, v2 data + 80% of the accent speakers, 5-fold (0.6 min, CPU) | `k6/` and [`models/v3/`](../../models/v3) |

Kaggle jobs: `voiceguard-k1-tts`, `voiceguard-k2-embed-asv`, `voiceguard-k2-embed-other`,
`voiceguard-k3-experiments`, `voiceguard-k4-drift` (owner `sudilay`).

---

## E1 – How much does the model degrade, and how much is shortcut learning? (RQ1)

| Model | ASVspoof eval (lab) | In-the-Wild (real world) | Piper fakes | Kokoro fakes |
|---|---|---|---|---|
| **Our model v1** (wav2vec2 layer 4 + LR) | 8.1% EER | 25.8% | 46–59% | 47–57% |
| **AASIST** | **0.83%** | 41.2% | 13–27% | 49–64% |
| AASIST-L | 0.99% | 46.4% | – | – |

95% CIs (speaker bootstrap): v1 ASVspoof 8.1% (7.0–9.2), In-the-Wild 25.8% (20.9–31.9).
Official min t-DCF on ASVspoof eval: v1 0.214, AASIST 0.028.

1. **Lab performance does not transfer.** AASIST: 0.83% in the lab, 41% on real-world data. v1 is worse in the lab but clearly better on real-world data (26%).
2. **New TTS tools fool both models** (EER mostly 45–60% on Piper/Kokoro).
3. **The lab threshold collapses.** A threshold set for 1% false alarms (Policy A) flags **19.8%** of real In-the-Wild recordings as fake with v1 and **55.9%** with AASIST.
4. **Shortcuts.** A model trained on raw audio is much better in the lab (1.3% vs. 8.1%), so part of the lab accuracy comes from silence/loudness cues; trimming silence raises AASIST's error from 0.83% to 19%. **Canonical preprocessing did not improve the real-world result** (25.0% raw vs. 25.8% canonical); its benefit is not relying on easily manipulated cues.
5. **Layer choice:** layer 4 was best on `asv_calib`. Later layers are slightly better on In-the-Wild (21–22%), but layers are not chosen on test data.

## E2 – Can drift be detected without labels? (RQ2)

Streams of 2,000 requests (change after 800), 20 repetitions per scenario, 5 signals, alarm thresholds
calibrated on no-drift streams. No pool was sampled with replacement.

| Scenario | Result |
|---|---|
| No change | **0 false alarms** (all signals, both window sizes) |
| Benign shift (In-the-Wild real speech) | all signals alarm in **100%** of streams |
| Benign shift (accented speakers) | most signals alarm in 55–100% |
| Attack, 5% of traffic | **no signal detects it** |
| Attack, 10% | only audio statistics (W=400: 95% for Piper, 5% for Kokoro) |
| Attack, 25% | audio statistics 100%, C2ST 40–80%, score KS only for Kokoro (70–90%) |

1. **Blind spot confirmed:** the change in the share of requests flagged as fake detected **no attack** (the model takes the new fakes for real) but alarmed on every benign shift.
2. **Drift ≠ attack:** label-free signals catch benign shifts much more easily than attacks. An alarm should trigger human review, not automatic retraining.
3. **Small attacks are invisible** at 5%; this motivates a labeled check set and random-sample review.
4. **Novelty rate never fired on attacks** (TTS speech is close to real LibriSpeech in embedding space).
5. **Audio statistics were the best signal**, but this may partly be a shortcut (TTS audio is cleaner).

## E3 – Is safe adaptation possible? (RQ3)

k fakes of one generator + k real LibriSpeech recordings added to training; mean over 5 seeds.

| Added | Piper (seen voices) EER | Piper (unseen voices) | Kokoro (unseen generator) | ASVspoof | In-the-Wild | Accepted |
|---|---|---|---|---|---|---|
| 0 (v1) | 46.2% | 59.2% | 57.4% | 8.1% | 25.8% | – |
| 10 Piper | 31.9% | 52.4% | 47.1% | 7.9% | 24.3% | 0% |
| 50 Piper | 18.4% | 42.6% | 34.4% | 7.7% | 22.6% | 20% |
| 150 Piper | 10.0% | 35.7% | 27.0% | 7.7% | 21.0% | **100%** |
| 472 Piper | **4.0%** | 30.3% | 20.4% | 7.8% | **20.8%** | **100%** |

Adapting with Kokoro shows the same trend (Kokoro EER 57% → 6% with 472 samples).

1. **Adaptation works** on the seen generator (46% → 4%).
2. **No forgetting:** ASVspoof is stable, In-the-Wild even improves.
3. **Generalization is partial** to unseen voices and the other generator.
4. **Threshold problem remains:** even at 4% EER only 34% of fakes are caught at the 1% false-alarm threshold.
5. **Acceptance rules:** few-sample models are rejected; ≥150 samples are accepted. **All 20 models trained on poisoned feedback (30% or 60% of fakes labeled real) were rejected** (by R1).

## E3b – Adaptation with both generators (K5)

Same protocol as E3, but each run adds k Piper **and** k Kokoro fakes (seen voices) plus up to 2k real
LibriSpeech recordings; R1 must hold for both generators. Mean over 5 seeds (EER %).

| Fakes added per generator | Piper seen | Piper unseen | Kokoro seen | Kokoro unseen | All lib_test | ASVspoof | In-the-Wild | Accepted |
|---|---|---|---|---|---|---|---|---|
| 0 (v1) | 46.2 | 59.2 | 57.4 | 47.1 | 52.3 | 8.1 | 25.8 | – |
| 10 | 29.1 | 48.7 | 31.0 | 35.5 | 35.4 | 8.0 | 23.9 | 0% |
| 50 | 14.1 | 35.5 | 16.0 | 27.7 | 23.5 | 8.1 | 22.6 | 20% |
| 150 | 8.7 | 29.2 | 8.6 | 20.3 | 18.6 | 8.1 | 21.8 | **100%** |
| 472 (all) | **5.0** | 25.8 | **5.7** | 16.4 | **15.8** | 8.3 | **21.6** | **100%** |

The model trained on the whole pool is saved as the candidate [`models/v2`](../../models/v2).
v1 → v2 at each model's own policy-A threshold (v1 5.90, v2 7.92):

| | v1 | v2 |
|---|---|---|
| lib_test EER, all fakes (95% CI) | 52.3% (43.7–61.8) | **15.8%** (10.3–20.8) |
| lib_test fakes caught / real flagged | 1.8% / 4.4% | **22.8%** / **0.4%** |
| In-the-Wild EER | 25.8% (20.9–31.9) | 21.6% (17.7–26.9) |
| In-the-Wild real flagged / fakes caught | 19.8% / 65.1% | **5.1%** / 34.1% |
| ASVspoof eval EER | 8.1% | 8.3% |
| Speech Accent Archive real flagged: native / non-native | 13.5% / 29.1% | **4.2% / 4.7%** |
| Arabic speakers flagged | 51.0% | 15.7% |

1. **Training on both generators works as well as training on one** (Piper 5.0%, Kokoro 5.7% EER) with no forgetting on ASVspoof.
2. **Unseen voices remain the weak point** (Piper 25.8%, Kokoro 16.4%); per voice, `en_US-ryan-high` (31.7%) and `am_fenrir` (21.6%) are almost never caught at the threshold (`k5/e3b_per_voice.csv`).
3. **v2 is more conservative on real speech:** far fewer false alarms on In-the-Wild real speech and on accented speakers (the accent gap nearly disappears), but it also catches fewer In-the-Wild fakes at its threshold (34% vs. 65%). This is a threshold trade-off, not only a better model; it should be discussed before promotion.
4. **Poisoning:** all 10 models trained with 30% or 60% of fakes labelled real were rejected (R1).

## E4 – Fairness

Speech Accent Archive test split, 1,052 real speakers reading the same paragraph.

| Group | Real recordings flagged as fake (Policy A) |
|---|---|
| Native English | 13.5% (9.7–17.6) |
| **Non-native** | **29.1%** (25.9–32.2) |
| Arabic | 51.0% |
| French / Korean / Spanish / Mandarin | 29% / 23% / 21% / 19% |

1. **The accent gap is real and not explained by recording quality:** controlling for SNR, bandwidth, duration and sex, non-native speakers are **2.2×** as likely to be flagged (95% CI 1.5–3.2, p = 0.0001).
2. **Adaptation narrows but does not close the gap** (overall 24.8% → 11.2%, odds ratio 1.8; Arabic still 29%).
3. **Gender:** small differences only (LibriSpeech FPR men 6.0% vs. women 2.9%; ASVspoof EER women 8.6% vs. men 6.3%).

## E4b – Accent mitigation: training on accented speech (K6)

v3 = v2's training data + 80% of the Speech Accent Archive speakers (real). 5-fold cross-validation over all
2,138 accent speakers (stratified by native language), so every speaker is scored once by a model that never
heard them; v1 and v2 never see this data. Note: this ablation uses `saa_test` speakers for training in
other folds, so it is reported separately from E4.

| Real accent speakers flagged as fake (Policy A) | v1 | v2 | v3 |
|---|---|---|---|
| Native English (95% CI) | 11.4% (9.0–13.8) | 2.8% (1.6–4.1) | 0.0% |
| Non-native (95% CI) | 28.9% (26.6–30.9) | 4.2% (3.3–5.2) | 0.1% |
| Odds ratio non-native, quality-controlled | 2.7 (2.0–3.6) | 1.2 (0.7–2.2), n.s. | – (almost no flags) |
| Arabic / Turkish | 36% / 35% | 11% / 3% | 0% / 0% |
| **Threshold-free accent AUC** (0.5 = score carries no accent information) | 0.66 | 0.62 | **0.50** |
| At the same operating point (5% of all accent speakers flagged): native / non-native | 2.1% / 6.1% | 2.9% / 5.8% | 4.0% / 5.4% |

Other test sets (v3: mean of the 5 fold models; Policy A):

| | v1 | v2 | v3 |
|---|---|---|---|
| ASVspoof eval EER | 8.1% | 8.3% | 9.5% |
| In-the-Wild EER | 25.8% | 21.6% | 20.9% |
| In-the-Wild real flagged / fakes caught | 19.8% / 65.1% | 5.1% / 34.1% | 0.5% / **6.9%** |
| All TTS fakes EER (lib_test) | 52.3% | 15.8% | 10.5% |
| TTS fakes caught / real LibriSpeech flagged | 1.8% / 4.4% | 22.8% / 0.4% | 18.3% / 0.0% |

1. **The accent signal disappears from the score** (threshold-free AUC 0.66 → 0.62 → 0.50). This is the cleanest fairness result; it does not depend on the threshold.
2. **v2's apparent fairness gain was mostly its threshold:** at the same operating point v2's gap (2.9 vs. 5.8) is close to v1's (2.1 vs. 6.1). v3 narrows it to 4.0 vs. 5.4.
3. **The 0% false-alarm rate of v3 is partly a dataset effect:** every accent recording reads the same paragraph in the same archive setting, so the model can also learn "this archive = real". There is no second accented dataset to test this.
4. **Cost:** the threshold rises (5.90 → 7.92 → ≈ 8.2), so v3 catches only 6.9% of In-the-Wild fakes at Policy A and ASVspoof EER worsens by about 1 point (rule R2's limit). Adding only real speech makes the model more conservative; the threshold policy has to be revisited (calibration on deployment-like data) before any of these models replaces v1.

## Limitations to state in the report
- Canonical preprocessing did not improve the real-world result.
- LibriSpeech calibration/validation sets are small (~240 real recordings), so Policy B and rule R3 are noisy.
- TTS audio is cleaner than real recordings; some signals may pick up that difference.
- Read speech only, no telephone channel.

---

## Files
| File | Content |
|---|---|
| `k3/k3_report.json` | E1 (all metrics with CIs, per test set and model), min t-DCF, shortcut ablation, thresholds, E3 summary, E4 |
| `k3/e1_layer_ablation.csv` | EER per wav2vec2 layer |
| `k3/e3_adaptation_runs.csv`, `k3/e3_summary.csv` | every adaptation run / mean ± std per setting, incl. R1–R4 |
| `k3/scores_per_file.csv.gz` | v1 and AASIST score for every one of the 166k files (higher = fake), with split, label, generator, voice, speaker, gender, native language, audio statistics |
| `k3/scores_adapted_piper_k150.csv.gz` | scores of the adapted model used in E4 |
| `k3/mlflow.db` | MLflow tracking DB: `mlflow ui --backend-store-uri sqlite:///results/interim/k3/mlflow.db` |
| `k4/e2_summary.csv` | false alarms, detection rate, delay per scenario × signal × window |
| `k4/e2_alarms.csv`, `k4/e2_window_signals.csv` | per stream / per window (for plots) |
| `k5/k5_report.json` | E3b summary, v1 vs. v2 test results with CIs, thresholds, pools |
| `k5/e3b_combined_runs.csv`, `k5/e3b_combined_summary.csv` | every combined run / mean ± std per setting, incl. R1–R4 |
| `k5/e3b_per_voice.csv`, `k5/e3b_fairness.json` | v1 vs. v2 per TTS voice; v1 vs. v2 accent and gender false-alarm rates |
| `k5/scores_v2.csv.gz` | v1 and v2 score for every file |
| `k6/k6_report.json` | E4b fairness (v1/v2/v3, both policies, CIs, logit, threshold-free AUC), other test sets, fold thresholds |
| `k6/e4b_saa_by_language.csv`, `k6/e4b_other_tests.csv` | false alarms per language and model; every test set per fold model |
| `k6/scores_saa_oof.csv.gz` | v1, v2 and out-of-fold v3 score and fold for every accent speaker |
| `k1/lib_manifest.csv` | every LibriSpeech/TTS file with split, generator, voice, text |
