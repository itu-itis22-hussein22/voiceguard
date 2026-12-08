# VoiceGuard

Detecting AI-generated speech with an end-to-end MLOps pipeline — YZV 448E (Fall 2026), team **Spoof Busters**.

VoiceGuard predicts whether a short English recording is real or AI-generated. The focus is the
operational side: noticing without labels when a new TTS tool starts fooling the model, confirming
the drop, and updating the model and its threshold safely (review, re-calibration, human approval,
rollback).

## Start here
| Document | What it is |
|---|---|
| [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) | **Full project context in one file — give this to a new teammate or an AI assistant first** |
| [`reports/`](reports) | Progress report and final report drafts (.tex + .pdf) and the figure script |
| [`results/interim/README.md`](results/interim/README.md) | **Interim results (E1–E4b) — start here for the progress report** |
| [`models/v1/`](models/v1) | `model_v1` for the prediction service (how to load it is in its README) |
| [`models/README.md`](models/README.md) | All model versions (v1, Piper-only, Kokoro-only, v2 = both, v3 = both + accents) with data, thresholds and results |
| [`docs/INTERIM_PLAN.md`](docs/INTERIM_PLAN.md) | Tasks, owners and experiment protocol for the progress report |
| [`docs/architecture.md`](docs/architecture.md) | Components and the interfaces between them |
| [`docs/team_brief.pdf`](docs/team_brief.pdf) | Architecture and feasibility summary |
| [`docs/proposal/proposal_submitted.pdf`](docs/proposal/proposal_submitted.pdf) | Submitted proposal |
| [`docs/Project_Guideline.pdf`](docs/Project_Guideline.pdf) | Course project guideline |

## Repository layout
```
src/voiceguard/      shared code: preprocessing, metrics, data splits (used by everything)
tests/               unit tests (pytest)
experiments/         Kaggle jobs: feasibility/ (done), interim/ (progress report)
results/             result files from the Kaggle jobs (interim/ = progress report)
models/              small model artifacts (v1)
services/api/        prediction service (FastAPI, Docker)        – Oguzhan
monitoring/          prediction log, drift signals, dashboards   – Furkan
data/                no data here; see data/README.md            – Ayah
docs/                plans, architecture, proposal, reports
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Team
| Member | Main responsibility |
|---|---|
| Ayah A M Hussein | Data pipeline |
| Sude Dilay Tunc | Modeling and evaluation |
| Oguzhan Celik | Serving and infrastructure |
| Furkan Şahin | Monitoring and retraining |

See [`CONTRIBUTING.md`](CONTRIBUTING.md) before pushing.
