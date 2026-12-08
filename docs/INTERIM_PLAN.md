# Interim (progress report) plan

**Deadline:** progress report, 11 December (4 pages excluding references: research questions, data,
methods, progress summary, obstacles/risks, references; `.tex` + `.pdf`).
**Goal of this sprint:** (1) turn the feasibility checks into proper, reproducible experiments for
RQ1–RQ3 and fairness, and (2) get a first version of every system component into this repository.

Status legend: ☐ not started · ◐ in progress · ☑ done

**Update (8 Dec):** K1–K6 are done (K5: both generators → candidate v2; K6: accent mitigation → ablation v3); results in [`results/interim/README.md`](../results/interim/README.md), model in [`models/v1/`](../models/v1). S1 can now use the real model.

---

## 1. Work packages and owners

| ID | Task | Owner | Definition of done |
|---|---|---|---|
| ☑ **R0** | Repo, shared package `src/voiceguard` (preprocessing, metrics, splits), tests | Sude | `pytest` green; docs in `docs/` |
| ☑ **K1** | TTS data generation v2 (Kaggle) | Sude | manifest + audio for all LibriSpeech splits, seen/unseen voices |
| ☑ **K2** | Embedding cache (Kaggle, GPU) | Sude | one embedding + audio-stats row for every file in every split |
| ☑ **K3** | Experiments E1, E3, E4 + model export (Kaggle, CPU) | Sude | result JSON/CSV + `model_v1/` artifact + MLflow runs |
| ☑ **K4** | Drift experiment E2 (Kaggle, CPU) | Sude | result JSON/CSV with delay / false alarms per signal |
| ☐ **D1** | Data pipeline: manifest builder, validation report, `dvc.yaml` | Ayah | `dvc repro` builds manifests from the Kaggle sources; validation report with schema + shortcut AUC |
| ☐ **S1** | Prediction service: FastAPI `/healthz`, `/v1/predict`, Dockerfile | Oguzhan | `docker compose up` → upload a WAV → JSON with `p_spoof`, `decision`, `model_version`, `latency_ms`; uses `model_v1/` from K3 and `voiceguard.preprocess` |
| ☐ **M1** | Monitoring: prediction log (SQLite), drift signals module, `/metrics` endpoint | Furkan | the service writes one log row per request; `monitoring/drift.py` computes the E2 signals on a window of logs |
| ☐ **P1** | Progress report (ICLR template on Overleaf) | all | see Section 7 |

Teammates' tasks (D1, S1, M1) only need the interfaces in `docs/architecture.md` and the files
produced by K3 (`model_v1/`). They do not depend on K1/K2/K4 finishing.

---

## 2. Shared experimental protocol (fixed before running anything)

- **Preprocessing:** `voiceguard.preprocess.canonical` (`pp-1.0`): 16 kHz mono, leading/trailing
  silence trimmed (`top_db=40`), RMS normalized to −23 dBFS, first 4 s (shorter clips repeated).
  Audio statistics (`audio_stats`) are computed on the untrimmed signal.
- **Encoder:** frozen `facebook/wav2vec2-base`, mean-pooled hidden states of layers 2, 4, 6, 9, 12
  are stored. The layer used by the model is chosen on `asv_calib` only (expected: layer 4).
- **Classifier:** `StandardScaler` + `LogisticRegression(C=0.1, class_weight="balanced")`,
  trained on ASVspoof train (all 25,380 files).
- **Score convention:** higher = fake (`p_spoof` direction). Labels: 1 = fake, 0 = real.
- **Thresholds (three policies, always reported separately):**
  - *Benchmark:* EER and TPR @ 1% FPR computed on each test set itself (oracle).
  - *Policy A (lab threshold):* fixed on `asv_calib` at 1% FPR, then applied unchanged.
  - *Policy B (re-calibrated):* the strictest of the 1%-FPR thresholds computed separately on
    `asv_calib` and on `lib_calib`, so that each calibration domain stays at ≤ 1% false alarms
    (pooling them would let the larger ASVspoof set dominate).
- **Uncertainty:** 95% bootstrap CIs (1,000 resamples, resampling speakers) for EER, TPR@1%FPR
  and Policy A/B FPR/TPR; adaptation experiments use 5 seeds. Note: `lib_calib` and `lib_val`
  have only ~250 real recordings each, so the Policy B threshold and rule R3 rest on a handful of
  false alarms and are noisy; k = 500 may use the whole adaptation pool (actual counts are logged).
- **Precision:** embeddings are computed in fp32 (as in the CPU service), not fp16.
- **Never used for any choice:** `asv_eval`, `itw_test`, `lib_test`, `saa_test`.

## 3. Data splits (implemented in `voiceguard.splits`, speaker-disjoint, seeded)

| Source | Split | Size (approx.) | Used for |
|---|---|---|---|
| ASVspoof 2019 LA train | `asv_train` | 25,380 | training |
| ASVspoof 2019 LA dev (by speaker, stratified by gender) | `asv_calib` / `asv_val` | ~12.4k / ~12.4k | layer + threshold choice / acceptance rules |
| ASVspoof 2019 LA eval | `asv_eval` | 71,237 | final test only |
| In-the-Wild (by speaker) | `itw_stream` / `itw_test` | ~16k / ~16k | drift streams (benign shift) / final test |
| LibriSpeech dev-clean + test-clean (80 speakers, gender-balanced, 4–12 s utterances, ≤25 per speaker) | `lib_ref` 20 spk / `lib_adapt` 20 / `lib_calib` 10 / `lib_val` 10 / `lib_test` 20 | ~500 / 500 / 250 / 250 / 500 real | source sentences for the drift-attack fakes / adaptation pool / Policy B threshold / acceptance rules / final test |
| Our TTS (Piper, Kokoro) — same sentences as the LibriSpeech split | same split names | one fake per sentence per generator; `lib_test` gets a seen-voice **and** an unseen-voice version | as above; unseen voices only in `lib_test` |
| LibriSpeech dev-other + test-other (by speaker, gender-balanced, 3–15 s) | `drift_ref` / `drift_live` | ~2,900 / ~2,900 real | real traffic for the drift experiment only: reference window / live stream (no recording appears in both) |
| Speech Accent Archive (by speaker, stratified by native language) | `saa_val` / `saa_test` | ~1,070 / ~1,070 real | fairness acceptance rule / fairness test |

Seen voices — Piper: lessac, amy, alan (GB); Kokoro: af_heart, am_michael, bf_emma.
Unseen voices — Piper: ryan, jenny (GB); Kokoro: af_bella, am_fenrir, bm_george.

## 4. Kaggle jobs (run order, inputs/outputs, cost)

Every job is first pushed once as a separate `-dry` job (tiny subsets, < 10 min) to catch errors;
only then the full run is pushed. `experiments/interim/build.py` embeds this repo's
`src/voiceguard` into each job script, so the jobs run exactly the code in the repo.
K3 and K4 are also run locally on synthetic data before pushing.

| Job | Hardware | Inputs | Outputs | Est. time |
|---|---|---|---|---|
| K1 `voiceguard-k1-tts` | GPU (Kokoro) + CPU (Piper) | LibriSpeech dev/test-clean and dev/test-other (download) | `lib_manifest.csv`, ~2,000 + ~5,800 real and ~5,000 TTS FLAC files (in tar archives) | ~45 min |
| K2a `voiceguard-k2-embed-asv` | GPU | ASVspoof 2019 LA | embeddings (5 layers, fp16) + stats + manifest for 121,461 files | ~1.5–2.5 h (slow dataset reads) |
| K2b `voiceguard-k2-embed-other` | GPU | ITW, SAA, K1 output | same for ~47k files + **AASIST scores on LibriSpeech/TTS files** | ~60 min |
| K3 `voiceguard-k3-experiments` | CPU | K2a, K2b, F1 AASIST scores | E1/E3/E4 results, `model_v1/`, MLflow file store | ~20–40 min |
| K4 `voiceguard-k4-drift` | CPU | K2a, K2b, K3 `model_v1` | E2 results | ~30–60 min |

K1 and K2a run in parallel; K2b waits for K1; K3 waits for K2a+K2b; K4 waits for K3.
Estimated GPU use: ~4–5 h of the 30 h weekly quota.

## 5. Experiments

### E1 — RQ1: degradation and shortcuts (K3)
- Model v1 (layer chosen on `asv_calib`). Report on `asv_eval`, `itw_test`, `lib_test` (real vs.
  Piper/Kokoro, seen and unseen voices): EER, TPR@1%FPR (benchmark), FPR/TPR under Policy A, 95% CIs.
- Same table for AASIST and AASIST-L (full-set scores from the feasibility run F1; LibriSpeech/TTS
  scores from K2b).
- min t-DCF on `asv_eval` for AASIST and v1 (official ASV scores; numpy fix for `np.float`).
- Layer ablation (2, 4, 6, 9, 12) — selection on `asv_calib`, reported on test sets for transparency.
- Shortcut ablation for our model: same layer and classifier trained on embeddings of the
  unprocessed audio (no trimming, no loudness normalization; layers 2 and 4) vs. canonical.

### E2 — RQ2: label-free drift detection (K4)
- **Baseline traffic:** 95% real + 5% known fakes (ASVspoof dev spoof). The reference window
  (1,000 requests) takes its real speech from `drift_ref`; the live streams take theirs from
  `drift_live`, so no recording is in both, and no recording repeats within a stream.
- **Streams:** 2,000 requests, change point after 800 (the live real pool of ~2,200 recordings must cover a stream without repeats).
  - S0 control: no change.
  - S1 benign shift: after the change point half of the real traffic comes from `itw_stream` real
    speech (step change); S1b the same with `saa_val` real speech (new accents / microphones).
    No new fakes.
  - S2/S3 attack: Piper / Kokoro fakes (seen voices, `lib_ref` sentences) make up 5%, 10% or 25% of
    traffic after the change point.
- **Signals per window** (W = 200 and 400): C2ST AUC on embeddings (PCA-32 + logistic regression,
  5-fold), per-request novelty rate (kNN distance to reference above its 99th percentile), score KS
  statistic, predicted-fake rate under Policy A, max PSI over audio statistics.
- **Alarm protocol:** each signal's alarm threshold = 99th percentile of that signal on 20
  calibration S0 streams; an alarm fires when 2 consecutive windows exceed the threshold, then the
  counter resets. Detection is measured on post-change windows only (fresh counter), so the
  minimum possible delay is 2W.
- **Metrics** (20 test streams per scenario, different seeds from calibration): false alarms per
  10k requests (S0 and pre-change windows), alarm rate under benign shifts (S1, S1b), detection delay in requests and
  detection rate within the 1,200 post-change requests (S2, S3).
- Key question: which signals fire for attacks but not for benign shifts?

### E3 — RQ3: safe adaptation (K3)
- Adapt v1 by adding k fakes of generator G (seen voices, `lib_adapt`) + k real `lib_adapt`
  recordings to ASVspoof train; k ∈ {0, 10, 50, 150, 500}, G ∈ {Piper, Kokoro}, 5 seeds.
- Report on `lib_test`: G seen voices, G unseen voices, the other generator (unseen generator);
  plus `asv_eval`, `itw_test`, real FPR on `lib_test`, accent FPR gap on `saa_test`;
  both Policy A and Policy B thresholds.
- **Acceptance rules (pre-registered, evaluated only on validation splits):**
  - R1: TPR on G fakes in `lib_val` (Policy B) improves by ≥ 10 points over the current model.
  - R2: EER on `asv_val` worsens by ≤ 1.0 point.
  - R3: real FPR on `lib_val` ≤ 2% (Policy B threshold).
  - R4: FPR gap (non-native − native English) on `saa_val` grows by ≤ 5 points.
  - (R5 latency: unchanged encoder, checked in S1 load tests.)
- **Corrupted feedback:** k = 150 with 30% and 60% of the new fakes labeled as real. Report whether
  R1–R4 reject these updates.

### E4 — fairness (K3)
- v1 and the adapted model (G = Piper, k = 150): real-speech FPR under Policies A and B on
  `saa_test` by native language (groups with ≥ 25 speakers), native vs. non-native, by sex;
  real FPR by gender on `lib_test`; EER by gender on `asv_eval`.
- Control analysis: logistic regression `flagged ~ non_native + est_snr_db + rolloff99_hz +
  duration_s + sex` on `saa_test`; odds ratio of `non_native` with 95% CI.

## 6. What the teammates' components must provide for the report
- **D1:** a manifest + validation run on at least one dataset, and the shortcut AUC table from the
  validation step (reuse the F0 numbers if the run is not finished).
- **S1:** a working container that serves `model_v1`, with one latency measurement on CPU
  (median / p95 over 50 requests of 4 s audio).
- **M1:** prediction log schema implemented and at least one drift signal computed from logs.
- Each owner writes 1–2 paragraphs for the report about their component: what works, what is left.

## 7. Progress report outline (ICLR template, 4 pages)
1. Introduction and research questions (RQ1–RQ3) — Sude
2. Data and preprocessing (sources, splits, shortcut analysis) — Ayah
3. Methods: model and evaluation protocol — Sude; system architecture — Oguzhan, Furkan
4. Progress: E1–E4 results (tables from K3/K4), component status — everyone for their part
5. Obstacles, risks and next steps — all
6. Ethics note and references — all

## 8. Risks and fallbacks
- **Slow Kaggle reads:** K2a may take > 2.5 h → split ASV into train/dev and eval jobs.
- **Kokoro install** (needs Python ≤ 3.12): use the tested `uv` Python 3.12 environment from F4.
- **A job fails late:** every job writes partial results after each stage; dry runs first.
- **Not enough time for D1/S1/M1:** the report describes them as in progress; experiments
  K1–K4 do not depend on them.

## 9. Saved outputs (for the report; nothing needs to be re-run to make tables or figures)
| Job | Files |
|---|---|
| K1 | `lib_manifest.csv` (every LibriSpeech/TTS file with split, voice, generator, duration), `k1_report.json` (counts, failures, generation time) |
| K2a / K2b | `meta_*.csv` (manifest + audio statistics incl. trimmed duration per file), `emb_*_L*.npy`, `embraw_*_L*.npy` (unprocessed audio, layers 2 and 4), `aasist_other.csv`, `k2_*_report.json` (counts, speakers per split, failed files) |
| K3 | `k3_report.json` (E1 with 95% CIs, min t-DCF, thresholds, E3 summary, E4), `e1_layer_ablation.csv`, `e3_adaptation_runs.csv`, `e3_summary.csv`, `scores_per_file.csv.gz` (v1 and AASIST score for every file), `scores_adapted_piper_k150.csv.gz`, `model_v1/`, `mlruns/` |
| K4 | `k4_report.json`, `e2_summary.csv` (false alarms per 10k, detection rate, delay per scenario/signal/window), `e2_alarms.csv` (per stream), `e2_window_signals.csv` (every window, for plots) |
