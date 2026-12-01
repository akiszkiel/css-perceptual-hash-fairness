"""Analyse results/diversity/diversity.csv (made by run_diversity.py).

For each (image, hash, threshold, mode) we take the attacks that still evade after
uint8 quantization (success_uint8) and compare the hashes of the modified images.

Outputs:
  results/diversity/diversity_summary.csv      one row per (hash, threshold, mode)
  results/diversity/diversity_cdf.png  CDF of pairwise hash distances between variants of
                                     the same image (paper's Fig. 4), diverse vs plain

Two numbers matter:
  median pairwise distance   how far apart the variants are (compare with T)
  caught_by_db               if the defender adds the other variants of the SAME image to
                             its database, the share of variants it would now flag
                             (min distance to another variant <= T). Lower = harder to defend.

Usage (repo root):
    python src/analyze_diversity.py
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HASH_LABELS = {"ahash": "aHash", "dhash": "dHash", "phash": "pHash", "phash_cont": "pHash cont.", "pdq": "PDQ"}
HASH_ORDER = ["ahash", "dhash", "phash", "phash_cont", "pdq"]
MODE_COLORS = {"diverse": "#257de0", "plain": "#f47230"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def pairwise(H, cont):
    H = np.stack(H)
    if cont:
        d = np.linalg.norm(H[:, None, :] - H[None, :, :], axis=2)
    else:
        d = (H[:, None, :] != H[None, :, :]).sum(axis=2).astype(float)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/diversity/diversity.csv")
    ap.add_argument("--out-csv", default="results/diversity/diversity_summary.csv")
    ap.add_argument("--fig", default="results/diversity/diversity_cdf.png")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    df = df[df.success_uint8 == True].dropna(subset=["final_hash"])  # noqa: E712
    pair_d, rows = {}, []
    for (h, thr, mode), g in df.groupby(["hash", "threshold", "mode"]):
        cont = h == "phash_cont"
        allp, caught, tot, kept = [], 0, 0, []
        for img, gi in g.groupby("image"):
            if len(gi) < 2:
                continue
            d = pairwise([np.array(json.loads(v)) for v in gi.final_hash], cont)
            iu = np.triu_indices(len(d), 1)
            allp.append(d[iu])
            np.fill_diagonal(d, np.inf)
            caught += int((d.min(axis=1) <= thr).sum())
            tot += len(d)
            kept.append(len(gi))
        if not allp:
            continue
        p = np.concatenate(allp)
        pair_d[(h, thr, mode)] = p
        rows.append(dict(hash=h, threshold=thr, mode=mode, n_images=len(kept), n_variants=tot,
                         median_pairwise=float(np.median(p)), mean_pairwise=float(p.mean()),
                         frac_pairs_gt_T=float((p > thr).mean()),
                         frac_identical=float((p == 0).mean()),
                         caught_by_db=caught / tot))
    s = pd.DataFrame(rows)
    s.to_csv(a.out_csv, index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))

    modes = [m for m in ("diverse", "plain") if m in set(s["mode"])]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), sharey=True)
    for ax, h in zip(axes, HASH_ORDER):
        thrs = sorted(s[s.hash == h].threshold.unique())
        for mode in modes:
            for k, thr in enumerate(thrs):
                p = pair_d.get((h, thr, mode))
                if p is None:
                    continue
                x = np.sort(p)
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=MODE_COLORS[mode],
                        ls="-" if k == 0 else "--", lw=1.8, label=f"{mode}, T={thr:g}")
        for k, thr in enumerate(thrs):
            ax.axvline(thr, color=INK2, lw=0.8, ls=":" if k else "-.")
        ax.set_title(HASH_LABELS[h], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("distance between two variants of one image", fontsize=8.5, color=INK2)
        ax.legend(frameon=False, fontsize=7.5, loc="lower right", labelcolor=INK2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("share of pairs (CDF)", fontsize=9, color=INK2)
    fig.suptitle("How different are repeated attacks on the same image?", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.9, "Blue = diverse attack, orange = plain attack (solid: first threshold, dashed: second). Vertical lines mark T. "
             "Curves further right = repeated attacks give more different hashes.",
             fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    fig.savefig(a.fig, dpi=170, facecolor="white")
    print(f"saved {a.out_csv} and {a.fig}")


if __name__ == "__main__":
    main()
