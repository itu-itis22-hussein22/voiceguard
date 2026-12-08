# Reports

| Folder | What | Status |
|---|---|---|
| `progress/` | Progress report (due 11 Dec): `progress_report.tex` + `.pdf` | complete draft; red `[TEAM: ...]` notes must be updated by Ayah, Oguzhan and Furkan, then removed |
| `final/` | Final report (due 28 Dec, ICLR format): `final_report.tex` + `.pdf` | draft; experiment sections written, red `[TODO: ...]` notes mark the system parts (DVC, API, monitoring service, update loop, load tests, authorship) |
| `figures/` | `make_figures.py` builds every figure from `results/interim/` | `python reports/figures/make_figures.py` |

Compile: `tectonic -X compile progress/progress_report.tex` (or upload the folder with `figures/` to Overleaf).
For the final report, add `iclr2025_conference.sty` and `.bst` from the official ICLR template to `final/`;
without them a close approximation of the layout is used.
