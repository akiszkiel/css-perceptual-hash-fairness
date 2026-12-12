"""Build the 5-column qualitative grid: Original | pHash (two T) | PDQ (two T), per category.

Run AFTER the generation loop that fills results/demo/<cat>_grid/.
Writes figures/category_grid_comparison.png (300 dpi).
"""

import json
import os

import matplotlib.pyplot as plt
from PIL import Image

CATS = ["animals", "vehicles", "objects"]
# (column label, hash, threshold-as-saved); hash None = the original image
COLS = [
    ("Original", None, None),
    ("pHash  T=6", "phash", "6.0"),
    ("pHash  T=14", "phash", "14.0"),
    ("PDQ  T=30", "pdq", "30.0"),
    ("PDQ  T=70", "pdq", "70.0"),
]


def load(cat, h, thr):
    d = f"results/demo/{cat}_grid"
    if h is None:
        return Image.open(f"{d}/phash_T6.0_orig.png"), None  # any run's original is the same image
    return Image.open(f"{d}/{h}_T{thr}_adv.png"), json.load(open(f"{d}/{h}_T{thr}.json"))


def main():
    os.makedirs("figures", exist_ok=True)
    nrows, ncols = len(CATS), len(COLS)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 2.8 * nrows))
    for i, cat in enumerate(CATS):
        for j, (label, h, thr) in enumerate(COLS):
            ax = axes[i, j]
            img, meta = load(cat, h, thr)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(label, fontsize=11)
            if j == 0:
                ax.set_ylabel(cat.capitalize(), fontsize=12, fontweight="bold")
            ax.set_xlabel("reference" if meta is None else f"SSIM {meta['ssim']:.3f}", fontsize=8)
    fig.suptitle("Visual effect of the attack across hashes and thresholds", fontsize=13, y=0.998)
    fig.tight_layout()
    out = "figures/category_grid_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
