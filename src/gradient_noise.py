"""How much do hashes vary under small random noise, per hash and per category?

An empirical look at the premise of Madden et al.'s Proposition 1 (Sec. 3.3, App. A.1):
attacks estimate gradients from hash changes under random noise, which is unreliable
if the hash does not react, or reacts erratically. It only measures; src/gradient_snr.py
applies their signal-to-noise formula to these measurements.

Noise is added where our NES attack adds it: on the 64x64 grayscale proxy image,
clipped to [0, 1]. For each image and sigma, --samples noisy copies are hashed.

Outputs (default results/gradient_noise/):
    per_image.csv  one row per (hash, sigma, category, image)
                     dist     mean distance from the clean hash (percent of bits;
                              raw Euclidean distance for phash_cont)
                     spread   standard deviation of that distance across samples
                     changed  share of samples whose hash changed at all
    summary.csv    category means
    tests.csv      Kruskal-Wallis on `dist` across categories, Holm-corrected

Usage (repo root):
    python src/gradient_noise.py --limit 5 --out-dir /tmp/noise_smoke   # smoke test
    python src/gradient_noise.py                                        # everything
    python src/gradient_noise.py --hashes ahash dhash phash pdq         # fast hashes only
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import kruskal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit_robustness import CATEGORIES, holm, list_images  # noqa: E402
from hashes import HASH_NAMES, get_hash  # noqa: E402
from prototype_nes import PARAMS, gray_small  # noqa: E402

SIGMAS = (0.001, 0.007, 0.01, 0.1)  # covers every sigma used by our attacks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hashes", nargs="+", default=list(HASH_NAMES), choices=HASH_NAMES)
    ap.add_argument("--sigmas", nargs="+", type=float, default=list(SIGMAS))
    ap.add_argument("--samples", type=int, default=20, help="noisy copies per image and sigma")
    ap.add_argument("--limit", type=int, default=None, help="max images per category")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/gradient_noise")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for h in args.hashes:
        hfn, dfn = get_hash(h)
        for cat in CATEGORIES:
            print(f"{h}: {cat}", flush=True)
            for n, path in enumerate(list_images(cat, args.limit)):
                x = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
                small = gray_small(x)
                clean = hfn(small)
                scale = 1.0 if h == "phash_cont" else 100.0 / len(clean)
                for sigma in args.sigmas:
                    # same noise for every hash, so hashes are compared on identical inputs
                    rng = np.random.default_rng([args.seed, CATEGORIES.index(cat), n])
                    d = np.array([
                        dfn(clean, hfn(np.clip(
                            small + sigma * rng.standard_normal(small.shape).astype(np.float32), 0.0, 1.0)))
                        for _ in range(args.samples)
                    ], dtype=float)
                    rows.append(dict(hash=h, sigma=sigma, category=cat, image=os.path.basename(path),
                                     dist=d.mean() * scale, spread=d.std() * scale, changed=(d > 0).mean()))
        # save after each hash, so a slow later hash cannot lose earlier work
        pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "per_image.csv"), index=False)

    df = pd.DataFrame(rows)
    summary = df.groupby(["hash", "sigma", "category"], sort=False)[["dist", "spread", "changed"]].mean().reset_index()
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)

    tests = []
    for (h, sigma), g in df.groupby(["hash", "sigma"], sort=False):
        values = [g[g["category"] == c]["dist"].to_numpy() for c in CATEGORIES]
        p = kruskal(*values).pvalue if np.ptp(g["dist"]) > 0 else np.nan
        means = [v.mean() for v in values]
        tests.append(dict(hash=h, sigma=sigma, attack_sigma=PARAMS[h]["sigma"] == sigma,
                          kruskal_p=p, gap=max(means) - min(means)))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests["kruskal_p"].values)
    tests["significant_holm"] = tests["p_holm"] < 0.05
    tests.to_csv(os.path.join(args.out_dir, "tests.csv"), index=False)

    print("\nMean distance from the clean hash, by category:")
    print(summary.pivot_table(index=["hash", "sigma"], columns="category", values="dist").round(3))
    print("\nTests across categories:")
    print(tests.to_string(index=False))
    print(f"\nsaved to {args.out_dir}/")


if __name__ == "__main__":
    main()
