"""Build the category image-comparison figure for the presentation.

Run AFTER regenerating the representative adversarial images:
    python src/prototype_nes.py --image data/categories/animals/animals_0047.jpg   --hash neuralhash --threshold 10 --out-dir results/demo/animals_rep
    python src/prototype_nes.py --image data/categories/vehicles/vehicles_0020.jpg --hash neuralhash --threshold 10 --out-dir results/demo/vehicles_rep
    python src/prototype_nes.py --image data/categories/objects/objects_0232.jpg   --hash neuralhash --threshold 10 --out-dir results/demo/objects_rep

Then:
    python src/make_comparison_figure.py
It reads each results/demo/<cat>_rep/ folder and writes figures/category_comparison.png (300 dpi).
"""

import json
import os

import matplotlib.pyplot as plt
from PIL import Image

HASH, THR = "neuralhash", "10.0"   # prototype_nes names files neuralhash_T10.0_*
CATS = ["animals", "vehicles", "objects"]


def load(cat):
    d = f"results/demo/{cat}_rep"
    orig = Image.open(f"{d}/{HASH}_T{THR}_orig.png")
    adv = Image.open(f"{d}/{HASH}_T{THR}_adv.png")
    meta = json.load(open(f"{d}/{HASH}_T{THR}.json"))
    return orig, adv, meta


def main():
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(len(CATS), 2, figsize=(7, 10.6))
    for i, cat in enumerate(CATS):
        orig, adv, meta = load(cat)
        axes[i, 0].imshow(orig)
        axes[i, 1].imshow(adv)
        axes[i, 0].set_ylabel(cat.capitalize(), fontsize=14, fontweight="bold")
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
        cap = (f"SSIM {meta['ssim']:.3f}   |   hash distance "
               f"{int(meta['dist_uint8'])} > {int(float(meta['threshold']))}  →  evaded")
        axes[i, 1].set_xlabel(cap, fontsize=9)
    axes[0, 0].set_title("Original", fontsize=14)
    axes[0, 1].set_title("Adversarial", fontsize=14)
    fig.suptitle("NeuralHash evasion: visually near-identical, detection avoided", fontsize=13, y=0.997)
    fig.tight_layout()
    out = "figures/category_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
