"""Plot the false-positive analysis from results/fpr/fpr.csv (made by fpr_analysis.py).

Writes to results/fpr/:
  fpr_by_category.png   per-hash panels: FPR for animals / objects / vehicles databases
  fpr_vs_threshold.png  FPR of the combined database against threshold position, all hashes

Usage (repo root):
    python src/plot_fpr.py
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Categorical slots 1-5, fixed order (reference palette, light mode).
CAT_COLORS = {"animals": "#257de0", "objects": "#f47230", "vehicles": "#00b894"}
HASH_COLORS = {"ahash": "#257de0", "dhash": "#f47230", "phash": "#00b894", "phash_cont": "#f2a600", "pdq": "#ee7fac",
               "neuralhash": "#7a5ac8"}
HASH_MARKERS = {"ahash": "o", "dhash": "s", "phash": "^", "phash_cont": "D", "pdq": "v", "neuralhash": "P"}
HASH_LABELS = {"ahash": "aHash", "dhash": "dHash", "phash": "pHash", "phash_cont": "pHash cont.", "pdq": "PDQ",
               "neuralhash": "NeuralHash"}
HASH_ORDER = ["ahash", "dhash", "phash", "phash_cont", "pdq", "neuralhash"]
N_ATTACKED = 2  # thresholds 1-2 were attacked in the main experiment (not for NeuralHash: 0, no attacks yet)
YLO = 2e-4  # bottom of the log axis (below the smallest nonzero rate, 1/2000)
FLOOR = 2.6e-4  # zero rates are drawn here as a dash


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=0.8)


def thr_label(t):
    return f"{t:g}"


def fig_by_category(df, out):
    hashes = [h for h in HASH_ORDER if h in set(df.hash)]
    fig, axes = plt.subplots(1, len(hashes), figsize=(3.4 * len(hashes), 4.2), sharey=True)
    cats = list(CAT_COLORS)
    w = 0.26
    for ax, h in zip(axes, hashes):
        d = df[df.hash == h]
        thrs = sorted(d.threshold.unique())
        x = np.arange(len(thrs))
        for j, c in enumerate(cats):
            r = d[d.database == c].set_index("threshold").loc[thrs]
            y = r.fpr.values
            pos = x + (j - 1) * w
            ax.bar(pos[y > 0], y[y > 0], w - 0.03, bottom=YLO, color=CAT_COLORS[c],
                   label=c.capitalize(), zorder=3)
            lo = np.maximum(y - r.fpr_lo.values, 0)
            hi = np.maximum(r.fpr_hi.values - y, 0)
            nz = y > 0
            ax.errorbar(pos[nz], y[nz], yerr=[lo[nz], hi[nz]], fmt="none", ecolor=INK2, elinewidth=0.9,
                        capsize=2, zorder=4)
            for p in pos[~nz]:  # zero flagged: a tick on the floor
                ax.plot([p], [FLOOR], marker="_", color=CAT_COLORS[c], ms=7, mew=2, zorder=4)
        ax.set_yscale("log")
        ax.set_ylim(YLO, 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([thr_label(t) for t in thrs])
        if h != "neuralhash":  # NeuralHash has not been attacked, so nothing to shade
            ax.axvspan(-0.5, N_ATTACKED - 0.5, color="#f9f9f9", zorder=0)
        ax.set_title(HASH_LABELS[h], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("threshold T", fontsize=9, color=INK2)
        style(ax)
    axes[0].set_ylabel("false-positive rate (log scale)", fontsize=9, color=INK2)
    axes[0].set_yticks([1e-3, 1e-2, 1e-1])
    axes[0].set_yticklabels(["0.1%", "1%", "10%"])
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK2)
    fig.suptitle("Same threshold, different content: false-positive rate by database category",
                 x=0.01, ha="left", fontsize=13, color=INK, y=1.0)
    fig.text(0.01, 0.91, "2,000 unrelated reference images vs a 250-image database per category. Shaded = thresholds "
             "attacked in the main experiment. Dash at the bottom = 0 of 2,000 flagged. Whiskers: 95% Wilson interval.",
             fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


def fig_vs_threshold(df, out):
    d = df[df.database == "all"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for h in [h for h in HASH_ORDER if h in set(d.hash)]:
        r = d[d.hash == h].sort_values("threshold")
        x = np.arange(1, len(r) + 1)
        y = np.maximum(r.fpr.values, FLOOR)
        ax.plot(x, y, color=HASH_COLORS[h], lw=2, marker=HASH_MARKERS[h], ms=7, mec="white", mew=1.2,
                label=HASH_LABELS[h], zorder=3)
    ax.axvspan(0.5, N_ATTACKED + 0.5, color="#f9f9f9", zorder=0)
    ax.text(0.56, 0.85, "attacked in main experiment\n(not NeuralHash: no attacks yet)", fontsize=8, color=INK2, va="top")
    ax.set_yscale("log")
    ax.set_ylim(YLO, 1.0)  # NeuralHash's 4th threshold (29 bits) flags ~73%
    ax.set_xlim(0.5, 4.5)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1st\n(smallest)", "2nd", "3rd", "4th\n(largest)"])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax.set_yticklabels(["0.1%", "1%", "10%", "100%"])
    ax.set_ylabel("false-positive rate (log scale)", fontsize=9, color=INK2)
    ax.set_xlabel("threshold position (the paper's four thresholds per hash)", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.8), labelcolor=INK2)
    style(ax)
    ax.set_title("Raising the threshold to resist the attack flags more innocent images",
                 fontsize=12, color=INK, loc="left", pad=26)
    ax.text(0, 1.02, "Combined 750-image database; 2,000 reference images. Points at the bottom = 0 flagged.",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/fpr/fpr.csv")
    ap.add_argument("--out-dir", default="results/fpr")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    if df.groupby("hash").threshold.nunique().min() < 4:
        print("note: fpr.csv has fewer than 4 thresholds for some hash; rerun fpr_analysis.py --threshold-idx 0 1 2 3")
    os.makedirs(a.out_dir, exist_ok=True)
    fig_by_category(df, os.path.join(a.out_dir, "fpr_by_category.png"))
    fig_vs_threshold(df, os.path.join(a.out_dir, "fpr_vs_threshold.png"))
    print(f"saved figures to {a.out_dir}/")


if __name__ == "__main__":
    main()
