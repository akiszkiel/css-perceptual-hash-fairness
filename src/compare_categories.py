"""Does the attack behave differently for different content categories?

Reads results/attacks/{animals,vehicles,objects}.csv (from run_experiment.py). For every
(hash, threshold) it compares the categories on:
  success_uint8   share of attacks that still evade after saving as an 8-bit image
  queries         cost of the attack (median NES queries)
  l2_per_pixel    size of the perturbation
  ssim, lpips     visual damage (lpips only if present for ALL categories)

Metrics other than success_uint8 use only attacks that succeeded after uint8
quantization. Tests: Kruskal-Wallis (3 independent groups, no normality assumption)
with epsilon^2 as effect size, chi-square for success_uint8; p-values are Holm-
corrected across all tests. Small p with a tiny effect size is not an important gap.

Usage (repo root):
    python src/compare_categories.py
    python src/compare_categories.py --check-old results/attacks/vehicles_old.csv   # new vs old vehicles run
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

CATS = ["animals", "objects", "vehicles"]
COLORS = {"animals": "#257de0", "objects": "#f47230", "vehicles": "#00b894"}
HASH_ORDER = ["ahash", "dhash", "phash", "phash_cont", "pdq", "neuralhash"]
HASH_LABELS = {"ahash": "aHash", "dhash": "dHash", "phash": "pHash", "phash_cont": "pHash cont.", "pdq": "PDQ", "neuralhash": "NeuralHash"}
METRICS = ["queries", "l2_per_pixel", "ssim", "lpips"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(res_dir):
    dfs = []
    for c in CATS:
        p = os.path.join(res_dir, f"{c}.csv")
        if os.path.exists(p):
            dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)
    df["success_uint8"] = df["success_uint8"].astype("boolean").fillna(False).astype(bool)
    return df


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def kw(groups):
    n = sum(len(g) for g in groups)
    k = len(groups)
    if any(len(g) < 3 for g in groups) or np.ptp(np.concatenate(groups)) == 0:
        return np.nan, np.nan
    h, p = stats.kruskal(*groups)
    return p, max(0.0, (h - k + 1) / (n - k))  # epsilon^2


def summarize(df):
    rows, tests = [], []
    for (h, t), g in df.groupby(["hash", "threshold"]):
        cats = [c for c in CATS if c in set(g.category)]
        for c in cats:
            gc = g[g.category == c]
            ok = gc[gc.success_uint8]
            row = dict(hash=h, threshold=t, category=c, n=len(gc), success_uint8=gc.success_uint8.mean())
            for m in METRICS:
                v = ok[m].dropna()
                row[f"{m}_median"] = v.median() if len(v) else np.nan
                row[f"{m}_q25"] = v.quantile(0.25) if len(v) else np.nan
                row[f"{m}_q75"] = v.quantile(0.75) if len(v) else np.nan
            rows.append(row)
        for m in METRICS:
            groups = [g[(g.category == c) & g.success_uint8][m].dropna().values for c in cats]
            if m == "lpips" and any(len(x) == 0 for x in groups):
                continue  # lpips missing for some category: do not test
            p, e = kw(groups)
            tests.append(dict(hash=h, threshold=t, metric=m, test="kruskal", p=p, effect=e))
        ct = pd.crosstab(g.category, g.success_uint8)
        if ct.shape == (len(cats), 2):
            p = stats.chi2_contingency(ct)[1]
            tests.append(dict(hash=h, threshold=t, metric="success_uint8", test="chi2", p=p, effect=np.nan))
    tdf = pd.DataFrame(tests)
    ok = tdf.p.notna()
    tdf.loc[ok, "p_holm"] = holm(tdf.loc[ok, "p"].values)
    return pd.DataFrame(rows), tdf


def plot(s, out):
    have_lpips = s["lpips_median"].notna().groupby(s.category).any().reindex(CATS).all()
    metrics = [("queries_median", "queries", "NES queries (median, IQR)", True),
               ("l2_per_pixel_median", "l2_per_pixel", "L2 per pixel (median, IQR)", False),
               ("ssim_median", "ssim", "SSIM (median, IQR)", False)]
    if have_lpips:
        metrics.append(("lpips_median", "lpips", "LPIPS (median, IQR)", False))
    fig, axes = plt.subplots(len(metrics), len(HASH_ORDER), figsize=(20, 2.9 * len(metrics)), squeeze=False)
    for r, (col, m, label, logy) in enumerate(metrics):
        for ci, h in enumerate(HASH_ORDER):
            ax = axes[r, ci]
            d = s[s.hash == h]
            thrs = sorted(d.threshold.unique())
            x = np.arange(len(thrs))
            for j, c in enumerate(CATS):
                dc = d[d.category == c].set_index("threshold").reindex(thrs)
                pos = x + (j - 1) * 0.22
                y = dc[col].values
                ax.errorbar(pos, y, yerr=[y - dc[f"{m}_q25"].values, dc[f"{m}_q75"].values - y], fmt="o", ms=5,
                            color=COLORS[c], ecolor=COLORS[c], elinewidth=1.4, capsize=2, label=c.capitalize())
            ax.set_xticks(x)
            ax.set_xticklabels([f"{t:g}" for t in thrs])
            ax.set_xlim(-0.6, len(thrs) - 0.4)
            if logy:
                ax.set_yscale("log")
            if r == 0:
                ax.set_title(HASH_LABELS[h], fontsize=11, color=INK, loc="left")
            if ci == 0:
                ax.set_ylabel(label, fontsize=8.5, color=INK2)
            if r == len(metrics) - 1:
                ax.set_xlabel("threshold T", fontsize=8.5, color=INK2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(AXIS)
            ax.tick_params(colors=INK2, labelsize=8)
            ax.yaxis.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.suptitle("Does the attack cost or damage differ by content category?", x=0.01, y=0.995, ha="left", fontsize=13, color=INK)
    note = "Dots: median over attacks that evade after 8-bit saving; bars: interquartile range."
    if not have_lpips:
        note += " LPIPS omitted: missing for at least one category."
    fig.text(0.01, 0.94, note, fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def check_old(new_path, old_path):
    """Is the rerun the same attack? Compare success/queries/L2 row by row."""
    a, b = pd.read_csv(old_path), pd.read_csv(new_path)
    key = ["category", "image", "hash", "threshold"]
    m = a.merge(b, on=key, suffixes=("_old", "_new"))
    print(f"rows: old={len(a)} new={len(b)} matched={len(m)}")
    for c in ("success", "success_uint8", "queries", "iters"):
        print(f"  {c}: identical in {(m[c + '_old'] == m[c + '_new']).mean():.1%} of matched rows")
    d = (m["l2_per_pixel_old"] - m["l2_per_pixel_new"]).abs().dropna()
    print(f"  l2_per_pixel: max abs diff {d.max():.2e}")
    if "lpips_new" in m:
        print(f"  lpips filled in new run: {m['lpips_new'].notna().mean():.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", default="results/attacks")
    ap.add_argument("--out-csv", default="results/category_comparison/category_comparison.csv")
    ap.add_argument("--out-tests", default="results/category_comparison/category_tests.csv")
    ap.add_argument("--fig", default="results/category_comparison/category_comparison.png")
    ap.add_argument("--check-old", default=None, help="old vehicles CSV to compare against results/attacks/vehicles.csv")
    a = ap.parse_args()

    if a.check_old:
        check_old(os.path.join(a.res_dir, "vehicles.csv"), a.check_old)
        return

    df = load(a.res_dir)
    s, t = summarize(df)
    s.to_csv(a.out_csv, index=False)
    t.to_csv(a.out_tests, index=False)
    pd.set_option("display.width", 220)
    print(f"{len(df)} attacks; categories: {sorted(df.category.unique())}")
    print("\nTests (Holm-corrected across all):")
    show = t.sort_values("p_holm")
    print(show.round(4).to_string(index=False))
    print(f"\n{(t.p_holm < 0.05).sum()} of {t.p_holm.notna().sum()} tests significant at 0.05 after correction")
    plot(s, a.fig)
    print(f"saved {a.out_csv}, {a.out_tests}, {a.fig}")


if __name__ == "__main__":
    main()
