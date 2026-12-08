"""Figures for the progress and final reports, built only from files in results/interim/.

  python reports/figures/make_figures.py      -> reports/figures/*.pdf (+ .png previews)
"""
import json
import pathlib

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "interim"
OUT = pathlib.Path(__file__).resolve().parent

# categorical slots (validated: adjacent CVD dE >= 11.8); text in neutral inks, never series colors
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def bar_labels(ax, bars, fmt="{:.1f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=INK)


# ---------------------------------------------------------------- E1: degradation
k3 = json.load(open(RES / "k3" / "k3_report.json"))
sets = [("asv_eval", "ASVspoof\neval"), ("itw_test", "In-the-\nWild"), ("lib_test_piper_seen", "Piper\nseen"),
        ("lib_test_piper_unseen", "Piper\nunseen"), ("lib_test_kokoro_seen", "Kokoro\nseen"),
        ("lib_test_kokoro_unseen", "Kokoro\nunseen")]
fig, ax = plt.subplots(figsize=(5.2, 2.2))
w = 0.38
for i, (m, lab) in enumerate([("v1", "Ours (v1)"), ("AASIST_raw", "AASIST")]):
    vals = [k3["E1"][m][s]["eer"] for s, _ in sets]
    bars = ax.bar([x + (i - 0.5) * (w + 0.02) for x in range(len(sets))], vals, w, color=C[i], label=lab)
    bar_labels(ax, bars)
ax.set_xticks(range(len(sets)), [l for _, l in sets])
ax.set_ylabel("EER (%)")
ax.set_ylim(0, 75)
ax.axhline(50, color=INK2, lw=0.8, ls=":")
ax.text(0.5, 51.5, "chance level (50%)", fontsize=6.5, color=INK2, ha="center")
ax.legend(loc="upper left", ncol=2)
ax.grid(axis="x", visible=False)
save(fig, "fig_e1_eer")

# ---------------------------------------------------------------- E3/E3b: adaptation curves
e3 = pd.read_csv(RES / "k3" / "e3_summary.csv")
e3 = e3[(e3.poisoned == False) & (e3.generator == "piper")].sort_values("k")  # noqa: E712
e3b = pd.read_csv(RES / "k5" / "e3b_combined_summary.csv")
e3b = e3b[e3b.poisoned == 0].sort_values("k_per_generator")
series = [("lib_test_piper_seen", "Piper, seen voices", "o"), ("lib_test_piper_unseen", "Piper, unseen voices", "s"),
          ("lib_test_kokoro_seen", "Kokoro, seen voices", "^"), ("lib_test_kokoro_unseen", "Kokoro, unseen voices", "D")]
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.3), sharey=True)
for ax, df, kcol, title in [(axes[0], e3, "k", "(a) adapted with Piper only"),
                            (axes[1], e3b, "k_per_generator", "(b) adapted with Piper + Kokoro")]:
    xs = [str(int(min(k, 472))) for k in df[kcol]]
    for (col, lab, mk), c in zip(series, C):
        ax.plot(xs, df[f"{col}_eer_mean"], color=c, lw=2, marker=mk, ms=4.5, label=lab,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.plot(xs, df["itw_test_eer_mean"], color=INK2, lw=1.2, ls="--", label="In-the-Wild")
    ax.plot(xs, df["asv_eval_eer_mean"], color=INK2, lw=1.2, ls=":", label="ASVspoof eval")
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_xlabel("added fakes per generator (k)")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("EER (%)")
axes[0].set_ylim(0, 65)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.3), fontsize=7)
save(fig, "fig_e3_adaptation")

# ---------------------------------------------------------------- E4/E4b: accent false alarms
k6 = json.load(open(RES / "k6" / "k6_report.json"))["fairness"]
models = [("v1", "v1\nASVspoof"), ("v2", "v2\n+ TTS fakes"), ("v3", "v3\n+ accents")]
fig, ax = plt.subplots(figsize=(3.6, 2.2))
for i, (grp, lab) in enumerate([("native", "native English"), ("non_native", "non-native")]):
    vals = [k6[m]["A"][grp]["fpr"] for m, _ in models]
    bars = ax.bar([x + (i - 0.5) * (w + 0.02) for x in range(3)], vals, w, color=C[i], label=lab)
    bar_labels(ax, bars)
ax.set_xticks(range(3), [l for _, l in models])
ax.set_ylabel("real speakers flagged as fake (%)")
ax.set_ylim(0, 35)
ax.legend(loc="upper right")
ax.grid(axis="x", visible=False)
save(fig, "fig_e4_accent")


# ---------------------------------------------------------------- graphical abstract
def box(ax, x, y, w_, h_, text, fc="#ffffff", ec=INK2, fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w_, h_, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=1))
    ax.text(x + w_ / 2, y + h_ / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, color=INK2, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


fig, ax = plt.subplots(figsize=(7.4, 3.1))
ax.set_xlim(-0.005, 1.012)
ax.set_ylim(0, 1)
ax.axis("off")
ax.grid(False)
for x, t in [(0.0, "PROBLEM"), (0.25, "PIPELINE (MLOps loop)"), (0.775, "EXPECTED OUTCOME")]:
    ax.text(x, 0.98, t, fontsize=8, fontweight="bold", color=INK2, va="top")
box(ax, 0.005, 0.52, 0.215, 0.38,
    "New TTS tools (Piper, Kokoro)\nfool a benchmark-trained\ndetector: only 1.8% of\ntheir fakes are caught at a\n1% false-alarm threshold", fs=6.6)
box(ax, 0.005, 0.08, 0.215, 0.38,
    "No labels in production,\nso the drop is silent.\nThe lab threshold flags 20%\nof real-world speech, and\nnon-native speakers about\n2.5x as often", fs=6.6)
ys = 0.70
stages = [(0.25, "Data\nDVC, splits,\nTTS data"), (0.375, "Training\nwav2vec 2.0\n+ log. reg.,\nMLflow"),
          (0.50, "Serving\nFastAPI,\nDocker,\nweb demo"), (0.625, "Monitoring\nlogs, drift\nsignals,\nalerts")]
for x, t in stages:
    box(ax, x, ys - 0.15, 0.11, 0.30, t, fs=6.6)
for (x1, _), (x2, _) in zip(stages[:-1], stages[1:]):
    arrow(ax, (x1 + 0.11, ys), (x2, ys))
box(ax, 0.30, 0.08, 0.435, 0.22, "Safe update: review a sample -> retrain (seconds, CPU)\n-> re-calibrate threshold -> acceptance rules R1-R4\n"
    "-> human approval -> promote, or roll back", fc="#f4f8fd", ec=C[0], fs=6.5)
arrow(ax, (0.68, ys - 0.15), (0.68, 0.30), color=C[0])
arrow(ax, (0.30, 0.19), (0.305, ys - 0.15), color=C[0], rad=-0.45)
ax.text(0.665, 0.42, "alarm = review,\nnot retrain", fontsize=6.2, color=INK2, ha="right", va="center")
box(ax, 0.775, 0.08, 0.22, 0.82,
    "A detector that stays\nreliable after deployment:\n\n- drift noticed without labels\n- a new generator learned\n  from few samples\n  (Piper EER 46% -> 4%)\n- no forgetting; poisoned\n  updates rejected\n- false alarms and accent\n  gap checked at every\n  update",
    fc="#f2fbf8", ec=C[2], fs=6.5)
save(fig, "graphical_abstract")
print("figures written to", OUT)
