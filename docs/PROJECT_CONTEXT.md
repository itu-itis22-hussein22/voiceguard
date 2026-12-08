# VoiceGuard – full project context (handoff document)

This file summarizes everything done so far, so that a teammate (or an AI assistant helping them) can pick
up the project without the earlier conversations. Details live in the linked files; this is the map.

---

## 1. The project in one paragraph

**VoiceGuard** (YZV 448E MLOps, Fall 2026, team *Spoof Busters*) is a service that predicts whether a short
English speech recording is **real (bona fide, label 0)** or **AI-generated (spoof, label 1)**. The course
is about MLOps, so the focus is not only the classifier but the **operational loop**: serve the model,
log predictions, notice **without labels** that traffic has changed (e.g. a new TTS tool appears), confirm
with a small amount of reviewed data, retrain, re-calibrate the threshold, check acceptance rules, get
human approval, and roll back if needed. Research questions:

- **RQ1** How much does a detector trained on a benchmark degrade on real-world audio and new TTS tools, and how much of its benchmark accuracy is shortcut learning (silence, loudness)?
- **RQ2** Can that degradation be detected without labels (drift signals)?
- **RQ3** Can the model be adapted safely with few new samples (no forgetting, no poisoning, acceptance rules)?
- **Fairness** Does the detector flag real accented (non-native) speakers as fake more often?

## 2. Team, roles, deadlines

| Member | Responsibility (from the submitted proposal) |
|---|---|
| Ayah A M Hussein | Data pipeline: ingestion, validation, splits, DVC, TTS data generation, privacy |
| Sude Dilay Tunc | Modeling: baselines, training, experiment tracking, evaluation |
| Oguzhan Celik | Serving: API, Docker, web demo, CI/CD, load test, scaling, rollback |
| Furkan Şahin | Monitoring: logging, drift detection, alerts, retraining, acceptance rules |

| Deliverable | Due | Status |
|---|---|---|
| Proposal | 19 Nov | submitted ([`docs/proposal/`](proposal)) |
| **Progress report** (4 pages, ICLR template, `.tex` + `.pdf`: RQs, data, methods, progress, obstacles) | **11 Dec** | experiments done; writing not started |
| Final report (8 pages ICLR, ethics section, authorship statement) | 28 Dec | – |
| Live demo | finals week (Jan) | – |

The proposal promised for the progress report: *a data pipeline, a first model and the API*. The first model
exists; the data pipeline (D1) and the API (S1) are **not started yet**.

Note on authorship: the TTS generation (K1) falls in Ayah's area and the drift experiment / acceptance rules
(K4, R1–R4) in Furkan's, but they were run from Sude's Kaggle account. The team should decide whether the
owners take them over or the authorship statement records this.

## 3. Constraints and decisions (keep these)

- No voice cloning of real people; generated speech uses only stock TTS voices. Uploaded audio is not stored by the service.
- All splits are **speaker-disjoint** and deterministic (`voiceguard.splits`, sha256 ranks, seed 2026).
- **Test splits (`asv_eval`, `itw_test`, `lib_test`, `saa_test`) are never used for any choice** (layer, threshold, hyper-parameters). One documented exception: the accent ablation K6 cross-validates over all Speech Accent Archive speakers (Section 7).
- Score convention everywhere: **higher = fake**. (AASIST natively outputs higher = real; it is negated.)
- Compute: Kaggle (account `sudilay`), jobs pushed with the Kaggle CLI. Large files (audio, embeddings) stay on Kaggle, not in Git.
- Only English, team-readable documents go into this repository.

## 4. Data

| Dataset | What | Use | Split names |
|---|---|---|---|
| ASVspoof 2019 LA (Kaggle `hahunavth/asvspoof2019-la`) | lab benchmark, 19 attack systems | training (train 25,380), calibration/validation (dev), lab test (eval) | `asv_train`, `asv_calib`, `asv_val`, `asv_eval` |
| In-the-Wild (Kaggle `abdallamohamed312/in-the-wild-audio-deepfake`) | real + deepfake audio of 58 public figures from online sources | real-world test, drift streams | `itw_stream`, `itw_test` |
| Speech Accent Archive (Kaggle `rtatman/speech-accent-archive`) | 2,138 real speakers (579 native English, 1,559 non-native, 200 languages) reading the same paragraph | fairness | `saa_val` (1,086), `saa_test` (1,052) |
| LibriSpeech dev/test-clean (openslr mirror `openslr.elda.org`) | 1,904 real read sentences, 80 speakers | real side of the TTS sets | `lib_ref`, `lib_adapt` (472), `lib_calib` (244), `lib_val` (241), `lib_test` (476) |
| LibriSpeech dev/test-other | 4,493 real recordings | real "live traffic" for drift | `drift_ref`, `drift_live` |
| **Our TTS fakes** (generated in K1) | the same LibriSpeech sentences spoken by **Piper** (2,380) and **Kokoro-82M** (2,380) | new-generator tests, adaptation | same `lib_*` splits |

TTS voices: *seen* (used in adaptation/calibration) Piper `en_US-lessac-medium`, `en_US-amy-medium`,
`en_GB-alan-medium`; Kokoro `af_heart`, `am_michael`, `bf_emma`. *Unseen* (only in `lib_test`): Piper
`en_US-ryan-high`, `en_GB-jenny_dioco-medium`; Kokoro `af_bella`, `am_fenrir`, `bm_george`.

Where the data is: the public datasets are on Kaggle. Generated audio + manifest are the output of the
private Kaggle job `sudilay/voiceguard-k1-tts`; embeddings are the outputs of `voiceguard-k2-embed-asv` and
`voiceguard-k2-embed-other`. Teammates need to be added as collaborators (or a private Kaggle dataset made
from these outputs) to use them. `results/interim/k1/lib_manifest.csv` lists every LibriSpeech/TTS file.

## 5. The model

- **Baseline AASIST / AASIST-L** (clovaai/aasist, pretrained on ASVspoof 2019 LA): end-to-end, raw waveform.
- **Our model v1** ([`models/v1`](../models/v1)): **frozen** `facebook/wav2vec2-base` (not fine-tuned) →
  mean-pooled hidden state of **layer 4** (chosen on `asv_calib`) → `StandardScaler` + `LogisticRegression(C=0.1,
  class_weight="balanced")`, trained on ASVspoof 2019 LA train. Only ~770 parameters are trained; retraining
  takes seconds on CPU because embeddings are cached.
- **Canonical preprocessing** `pp-1.0` (`voiceguard.preprocess.canonical`): 16 kHz mono, trim silence
  (`top_db=40`), RMS −23 dBFS, first 4 s (tiled if shorter), then per-clip zero-mean/unit-variance.
- **Thresholds:** Policy A = 1% FPR on `asv_calib` (v1: 5.90). Policy B = max(Policy A, 1% FPR on
  `lib_calib`) (v1: 7.90). Also reported: EER and TPR@1%FPR computed on the test set itself (oracle).
- **Acceptance rules** for a retrained model (validation splits only): R1 ≥ +10 points TPR on `lib_val` for
  the new generator at Policy B; R2 `asv_val` EER worse by ≤ 1 point; R3 `lib_val` real FPR ≤ 2%; R4 accent
  gap on `saa_val` grows by ≤ 5 points.
- **Candidate v2** ([`models/v2`](../models/v2)): same as v1 plus 944 Piper+Kokoro fakes (seen voices) and
  472 real LibriSpeech recordings. Passed R1–R4; **not promoted yet** (see Section 8).

All model versions and their numbers: [`models/README.md`](../models/README.md).

## 6. What was done, in order

1. **Planning and feasibility (F0–F7, Kaggle)** – data checks, shortcut check, AASIST reproduction
   (0.83% EER on ASVspoof eval, as in the paper), TTS generation test, first wav2vec2 model, small adaptation,
   drift and fairness pilots. Code: `experiments/feasibility/`, results: `results/feasibility/`.
2. **Proposal** written and submitted; **team brief** (`docs/team_brief.pdf`) summarizes architecture and feasibility.
3. **Repository** with shared package `src/voiceguard` (`preprocess`, `metrics`, `splits`, `drift`) and 13 unit tests.
4. **Interim plan** fixed before running ([`docs/INTERIM_PLAN.md`](INTERIM_PLAN.md)).
5. **Interim Kaggle jobs** (code in `experiments/interim/`, results in `results/interim/`):

| Job | What | Runtime |
|---|---|---|
| K1 | LibriSpeech splits + 4,760 TTS fakes (Piper CPU, Kokoro GPU), 0 failures | 54 min |
| K2 | wav2vec2 embeddings (layers 2/4/6/9/12, canonical + raw) and audio statistics for all 166,535 files; AASIST scores for LibriSpeech/TTS | ~2 h (GPU) |
| K3 | E1 (degradation, shortcuts, layer ablation, min t-DCF), E3 (adaptation per generator, poisoning, acceptance rules), E4 (fairness), export of v1, MLflow (63 runs) | 12 min |
| K4 | E2 drift: 5 label-free signals, no-change / benign / attack streams, 20 repetitions | 9 min |
| K5 | E3b: adaptation with Piper **and** Kokoro together → candidate v2 | 3.5 min |
| K6 | E4b: accent mitigation, v2 data + 80% of the accent speakers, 5-fold → ablation model v3 | 0.6 min |
| K7 | Export of the E3 single-generator models (Piper-only, Kokoro-only) as artifacts | 1 min |

How the jobs are built: `python experiments/interim/build.py [--dry] <job>` writes `experiments/interim/build/<job>/`
(the template plus an embedded copy of `src/voiceguard`), then `kaggle kernels push -p <that folder>`.
`make_synthetic.py` creates fake K2-style inputs so K3–K6 can be tested locally first.

## 7. Key results (full tables: [`results/interim/README.md`](../results/interim/README.md))

**E1 – degradation (EER %)**

| Model | ASVspoof eval | In-the-Wild | Piper fakes | Kokoro fakes |
|---|---|---|---|---|
| v1 | 8.1 (7.0–9.2) | 25.8 (20.9–31.9) | 46–59 | 47–57 |
| AASIST | 0.83 | 41.2 | 13–27 | 49–64 |

- The lab threshold (Policy A) flags 19.8% (v1) / 55.9% (AASIST) of real In-the-Wild speech as fake.
- v1 catches only 1.8% of our TTS fakes at Policy A: new TTS tools are invisible to it.
- Shortcuts: v1 on raw (untrimmed) audio gets 1.3% on ASVspoof vs. 8.1% canonical; AASIST rises to 19% when silence is trimmed. Canonical preprocessing did **not** improve the real-world result (25.0 raw vs. 25.8).
- min t-DCF: v1 0.214, AASIST 0.028.

**E2 – label-free drift detection**: no false alarms on no-change streams; benign shifts (In-the-Wild, accents)
trigger alarms in 55–100% of streams; a 5% attack is never detected; at 10% only audio statistics detect it;
the share of "fake" predictions never moves under attack (the model takes new fakes for real). Conclusion:
an alarm means "review", not "retrain"; a small labelled check set is needed.

**E3 – adaptation per generator**: Piper EER 46.2 → 4.0 with 472 samples (Kokoro 57 → 6), no forgetting on
ASVspoof, In-the-Wild improves to ~21%; partial transfer to unseen voices/other generator; acceptance rules
reject k ≤ 10 and accept k ≥ 150; all 20 poisoned models (30%/60% flipped labels) rejected.

**E3b – both generators (v2)**: all-TTS EER 52.3 → 15.8; Piper seen 5.0, Kokoro seen 5.7, unseen voices 16–26;
at its own threshold v2 flags 0.4% of real LibriSpeech, 5.1% of real In-the-Wild (v1: 19.8%) but catches fewer
In-the-Wild fakes (34% vs. 65%) – a threshold trade-off. Poisoned combined models: all rejected.

**E4 – fairness (v1, `saa_test`)**: real non-native speakers flagged 29.1% vs. native 13.5% (Arabic 51%);
odds ratio 2.2 (1.5–3.2) after controlling for SNR, bandwidth, duration and sex. v2 shows 4.7% vs. 4.2%,
but part of that comes from its higher threshold (7.92 vs. 5.90).

**E4b – accent mitigation (K6, model v3 = v2 data + 80% of accent speakers, 5-fold)**: real accent
speakers flagged, native / non-native: v1 11.4% / 28.9%, v2 2.8% / 4.2%, v3 0.0% / 0.1%. Threshold-free accent
AUC 0.66 → 0.62 → 0.50 (accent no longer visible in the score). At an equal operating point v2's gap is close to
v1's, i.e. v2's gain was mostly its threshold. Cost of v3: threshold ≈ 8.2, only 6.9% of In-the-Wild fakes
caught at Policy A, ASVspoof EER 9.5%. Caveat: all accent recordings read the same paragraph in one archive,
so part of v3's 0% may be "this archive = real". Model: [`models/v3`](../models/v3) (ablation, not for deployment).

Report drafts: [`reports/`](../reports) (progress report complete except teammates' status notes; final report draft with TODOs for the system parts).

## 8. Open decisions and next steps

Progress report (11 Dec):
- **D1 (Ayah)** manifest builder + validation report (schema, shortcut AUC) + `dvc.yaml`.
- **S1 (Oguzhan)** FastAPI `/healthz`, `/v1/predict` (returns `p_spoof`/score, `decision`, `model_version`, `latency_ms`) + Dockerfile, using `models/v1` and `voiceguard.preprocess`; measure CPU latency (~0.4 s per 4-s clip expected).
- **M1 (Furkan)** prediction log (SQLite) + drift signals on log windows (`voiceguard.drift`) + `/metrics`.
- Report on Overleaf (ICLR template); results tables and 3–4 figures from `results/interim/`.

Decisions for the team:
- Promote v2 (or v3) over v1? Trade-off: far fewer false alarms on real speech, fewer In-the-Wild fakes caught at the threshold.
- Authorship of K1/K4 (Section 2).
- Data sharing: add teammates as collaborators on the Kaggle jobs or create a private Kaggle dataset.

Final (28 Dec): retraining loop end-to-end (MLflow registry, acceptance rules, approval, rollback), threshold
strategy (re-calibration + uncertain band for human review), monitoring dashboard (Prometheus/Grafana) and
alerts, review queue + feedback endpoint, load test, web demo, traffic simulator, model card, robustness
(noise/codec) and further ablations (layers, MLP head, voice diversity, real-vs-fake contribution,
In-the-Wild-based calibration), ethics section.

Known limitations to state: canonical preprocessing did not help on real-world data; LibriSpeech
calibration/validation sets are small (~240 real); TTS audio is cleaner than real recordings (some signals may
exploit that); read speech only, no telephone channel; the accent data is all real speech reading one paragraph.
