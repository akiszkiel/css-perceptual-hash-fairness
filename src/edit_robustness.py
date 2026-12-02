"""Robustness of each hash to benign image edits, compared across content categories.

Follows Madden et al. (2024) App. A.2 / Table 3: apply ordinary edits (JPEG
compression, resize, vignette filter, rotation, plus mirror and crop) and ask
whether the edited image's hash moves farther from the original than the
hash's match threshold. If it does, the edit "evades" matching, so a high rate
means the hash is NOT robust to that edit.

Thresholds are the same per-hash thresholds used in the attack experiments
(hashes.THRESHOLDS), so rates are comparable with the attack results.

Outputs (repo root):
    results/edit_robustness/edit_distances.csv     one row per (category, image, hash, edit): raw distance
    results/edit_robustness/edit_summary.csv       evasion rate per (hash, threshold, edit, category) + Wilson CI
    results/edit_robustness/edit_tests.csv         chi-square across categories per (hash, threshold, edit), Holm-corrected
    results/edit_robustness/edit_robustness.png

Usage (repo root):
    python src/edit_robustness.py                 # everything, thresholds idx 0 and 1
    python src/edit_robustness.py --limit 10 --out-dir /tmp/edit_smoke   # quick smoke test, keeps saved results
    python src/edit_robustness.py --hashes neuralhash   # adds NeuralHash, merging into the saved results
"""

import argparse
import io
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2_contingency

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hashes import HASH_NAMES, JAIN_HASHES, THRESHOLDS, get_hash  # noqa: E402

CATEGORIES = ("animals", "objects", "vehicles")
DATA_DIR = "data/categories"


# ---------------------------------------------------------------- edits ----
def jpeg(quality):
    def f(img):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return f


def resize_roundtrip(scale):
    """Resize by `scale`, then back to the original size."""
    def f(img):
        w, h = img.size
        small = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    return f


def vignette(strength):
    """Darken towards the corners: factor = 1 - strength * (r / r_max)^2."""
    def f(img):
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2) / (((h - 1) / 2) ** 2 + ((w - 1) / 2) ** 2)
        out = arr * (1.0 - strength * r2)[..., None]
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return f


def rotate(angle):
    """Rotate in place (no expand); fill exposed corners with the image's mean colour."""
    def f(img):
        fill = tuple(int(v) for v in np.asarray(img, dtype=np.float32).reshape(-1, 3).mean(axis=0))
        return img.rotate(angle, resample=Image.BILINEAR, fillcolor=fill)
    return f


def mirror(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def center_crop_resize(frac):
    """Keep the central `frac` of each side, resize back to the original size."""
    def f(img):
        w, h = img.size
        cw, ch = round(w * frac), round(h * frac)
        left, top = (w - cw) // 2, (h - ch) // 2
        return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BILINEAR)
    return f


EDITS = {
    "jpeg_q90": jpeg(90), "jpeg_q70": jpeg(70), "jpeg_q50": jpeg(50), "jpeg_q30": jpeg(30),
    "resize_0.5": resize_roundtrip(0.5), "resize_0.75": resize_roundtrip(0.75), "resize_1.5": resize_roundtrip(1.5),
    "vignette_0.3": vignette(0.3), "vignette_0.6": vignette(0.6), "vignette_0.9": vignette(0.9),
    "rotate_5": rotate(5), "rotate_15": rotate(15), "rotate_45": rotate(45), "rotate_90": rotate(90),
    "mirror": mirror,
    "crop_0.9": center_crop_resize(0.9), "crop_0.75": center_crop_resize(0.75),
}


# ----------------------------------------------------------------- stats ----
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaNs are left as NaN and ignored)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


# ------------------------------------------------------------------ main ----
def list_images(category, limit):
    d = os.path.join(DATA_DIR, category)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return [os.path.join(d, f) for f in files[:limit]]


def to_float(img):
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def compute_distances(hash_names, limit):
    hashers = {h: get_hash(h) for h in hash_names}
    rows = []
    for cat in CATEGORIES:
        paths = list_images(cat, limit)
        print(f"{cat}: {len(paths)} images", flush=True)
        for n, path in enumerate(paths, 1):
            img = Image.open(path).convert("RGB")
            orig = {h: hashers[h][0](to_float(img)) for h in hash_names}
            for edit_name, edit in EDITS.items():
                edited = to_float(edit(img))
                for h in hash_names:
                    hfn, dfn = hashers[h]
                    rows.append((cat, os.path.basename(path), h, edit_name, float(dfn(orig[h], hfn(edited)))))
            if n % 50 == 0:
                print(f"  {cat}: {n}/{len(paths)}", flush=True)
    return pd.DataFrame(rows, columns=["category", "image", "hash", "edit", "dist"])


def summarise(dist_df, threshold_idx):
    rows, tests = [], []
    for h in dist_df["hash"].unique():
        for ti in threshold_idx:
            T = THRESHOLDS[h][ti]
            sub = dist_df[dist_df["hash"] == h].copy()
            sub["evaded"] = sub["dist"] > T
            for edit, g in sub.groupby("edit", sort=False):
                counts = []
                for cat in CATEGORIES:
                    gc = g[g["category"] == cat]
                    k, n = int(gc["evaded"].sum()), len(gc)
                    lo, hi = wilson(k, n)
                    rows.append({"hash": h, "threshold": T, "edit": edit, "category": cat, "n": n,
                                 "evaded": k, "evasion_rate": k / n if n else np.nan,
                                 "ci_lo": lo, "ci_hi": hi, "median_dist": gc["dist"].median()})
                    counts.append((k, n - k))
                table = np.array(counts)
                p = np.nan
                # chi-square needs variation: skip if every image evaded or none did
                if table[:, 0].sum() > 0 and table[:, 1].sum() > 0:
                    p = chi2_contingency(table)[1]
                tests.append({"hash": h, "threshold": T, "edit": edit, "chi2_p": p})
    summary = pd.DataFrame(rows)
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests["chi2_p"].values)
    tests["significant_holm"] = tests["p_holm"] < 0.05
    return summary, tests


def plot(summary, hash_names, threshold_idx, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ti = threshold_idx[-1]  # plot the larger of the chosen thresholds
    fig, axes = plt.subplots(len(hash_names), 1, figsize=(11, 2.6 * len(hash_names)), sharex=True)
    axes = np.atleast_1d(axes)
    edits = list(EDITS)
    x = np.arange(len(edits))
    width = 0.27
    for ax, h in zip(axes, hash_names):
        T = THRESHOLDS[h][ti]
        for j, cat in enumerate(CATEGORIES):
            s = summary[(summary["hash"] == h) & (summary["threshold"] == T) & (summary["category"] == cat)]
            s = s.set_index("edit").loc[edits]
            ax.bar(x + (j - 1) * width, 100 * s["evasion_rate"], width, label=cat)
        ax.set_ylabel(f"{h} (T={T})\nevasion %")
        ax.set_ylim(0, 100)
    axes[0].legend(ncol=3, loc="upper right")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(edits, rotation=60, ha="right")
    fig.suptitle("Share of benign edits that evade matching (higher = less robust)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hashes", nargs="+", default=list(JAIN_HASHES), choices=HASH_NAMES)
    ap.add_argument("--threshold-idx", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--limit", type=int, default=None, help="max images per category (smoke test)")
    ap.add_argument("--out-dir", default="results/edit_robustness",
                    help="where to write outputs (use another folder for smoke tests so saved results are kept)")
    args = ap.parse_args()

    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    dist_path = os.path.join(out, "edit_distances.csv")
    dist_df = compute_distances(args.hashes, args.limit)
    # Merge with earlier runs: hashes not recomputed now keep their stored distances,
    # so `--hashes neuralhash` adds NeuralHash without redoing (or losing) the others.
    if os.path.exists(dist_path):
        old = pd.read_csv(dist_path)
        dist_df = pd.concat([old[~old["hash"].isin(args.hashes)], dist_df], ignore_index=True)
    dist_df.to_csv(dist_path, index=False)
    all_hashes = [h for h in HASH_NAMES if h in set(dist_df["hash"])]

    summary, tests = summarise(dist_df, args.threshold_idx)
    summary.to_csv(os.path.join(out, "edit_summary.csv"), index=False)
    tests.to_csv(os.path.join(out, "edit_tests.csv"), index=False)
    plot(summary, all_hashes, args.threshold_idx, os.path.join(out, "edit_robustness.png"))

    print("\nEvasion rate (%) averaged over categories, by hash x edit family, at the larger threshold:")
    ti = args.threshold_idx[-1]
    s = summary.copy()
    s["T"] = s["hash"].map(lambda h: THRESHOLDS[h][ti])
    s = s[s["threshold"] == s["T"]]
    s["family"] = s["edit"].str.split("_").str[0]
    print((100 * s.pivot_table(index="hash", columns="family", values="evasion_rate", aggfunc="mean")).round(1))
    print(f"\nSignificant category differences (Holm p<0.05): {int(tests['significant_holm'].sum())} of {len(tests)} tests")
    print(f"saved to {out}/: edit_distances.csv, edit_summary.csv, edit_tests.csv, edit_robustness.png")


if __name__ == "__main__":
    main()
