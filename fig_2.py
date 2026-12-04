"""Draws Fig. 2 (Single column, 3.5 in) from per_session.csv.
Usage: python make_fig2.py results/per_session.csv results/Fig2"""
import csv
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t15_prior_contribution import spearman_perm
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["vocab"] == "125000"]
f = lambda k: np.array([float(r[k]) for r in rows]) * 100
day = np.array([int(r["day"]) for r in rows])
out = sys.argv[2]

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True,
                           gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.12})

gap = np.where(np.diff(day) > 60)[0] + 1
segs = np.split(np.arange(len(day)), gap)


def plot_series(ax, key, marker, fill, label, color):
    y, lo, hi = f(key), f(key + "_lo"), f(key + "_hi")
    for i, s in enumerate(segs):
        ax.plot(day[s], y[s], "-", color=color, lw=0.7)
    ax.errorbar(day, y, yerr=[y - lo, hi - y], fmt=marker, ms=3.5, color=color,
                mfc=fill if fill else color, mec=color, elinewidth=0.6, capsize=1.5, label=label)


plot_series(a, "PER_raw", "o", "white", r"Before prior (PER$_\mathrm{raw}$)", "black")
plot_series(a, "PER_LM", "s", None, r"After prior (PER$_\mathrm{LM}$)", "0.45")
a.set_ylabel("Phoneme error rate (%)")
a.set_ylim(0, 22); a.set_yticks([0, 5, 10, 15, 20])
a.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.5)
a.text(0.02, 0.99, "(a)", transform=a.transAxes, va="top", fontweight="bold")

y, lo, hi = f("RelCorr"), f("RelCorr_lo"), f("RelCorr_hi")
for s in segs:
    b.plot(day[s], y[s], "-", color="black", lw=0.7)
b.errorbar(day, y, yerr=[y - lo, hi - y], fmt="D", ms=3, color="black",
           elinewidth=0.6, capsize=1.5)
b.set_ylabel("Removed by prior (%)")
b.set_ylim(0, 108); b.set_yticks([0, 20, 40, 60, 80, 100])
b.set_xlabel("Post-implant day")
b.text(0.02, 0.99, "(b)", transform=b.transAxes, va="top", fontweight="bold")
rho, p, _ = spearman_perm(day, y)
b.text(0.98, 0.06, rf"Spearman  = {rho:.2f}, p = {p:.3f}", transform=b.transAxes,
       ha="right", va="bottom", fontsize=7)

for ax in (a, b):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.subplots_adjust(left=0.18, right=0.97, top=0.98, bottom=0.11)
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=300)