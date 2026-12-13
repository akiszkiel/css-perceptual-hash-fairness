"""Signal-to-noise ratio of the NES gradient estimate, after Madden et al. (App. A.1).

Their argument: the gradient estimate g = (1/K) sum_k (1/beta) u_k Dh(h, H(I + beta u_k))
sees the random variation of the hash as noise Z with variance sigma^2. Dividing by beta
amplifies it to a noise power of sigma^2 / beta^2. With signal power normalised to 1:

    SNR (dB) = -10 log10(sigma^2 / beta^2) = 20 log10(beta / sigma)

They quote sigma ~ 0.1, beta ~ 0.001 -> SNR well below -40 dB.

We plug in our own measurements from src/gradient_noise.py: beta = the noise sigma we add
to the 64x64 proxy, and sigma = the spread (std over noisy copies) of the hash distance,
as a fraction of the hash bits. Reads results/gradient_noise/per_image.csv, so no hashing
is redone.

Outputs (results/gradient_noise/snr.csv): one row per (hash, beta, category) with
    sigma_hash   root-mean-square spread of the distance (fraction of bits)
    snr_db       20 log10(beta / sigma_hash), unit signal; NaN if the hash never moved
    changed      share of noisy copies whose hash changed at all
phash_cont is left out: its distance is a raw Euclidean value, not a fraction of bits.

Usage (repo root):  python src/gradient_snr.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from prototype_nes import PARAMS  # noqa: E402

IN = "results/gradient_noise/per_image.csv"
OUT = "results/gradient_noise/snr.csv"


def main():
    d = pd.read_csv(IN)
    d = d[d.hash != "phash_cont"]
    rows = []
    for (h, beta, cat), g in d.groupby(["hash", "sigma", "category"], sort=False):
        sig = np.sqrt(np.mean((g.spread / 100.0) ** 2))  # percent of bits -> fraction
        rows.append(dict(hash=h, beta=beta, category=cat, sigma_hash=sig,
                         snr_db=20 * np.log10(beta / sig) if sig > 0 else np.nan,
                         changed=g.changed.mean(), attack_beta=PARAMS[h]["sigma"] == beta))
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False)
    piv = out.groupby(["hash", "beta"])[["sigma_hash", "snr_db", "changed"]].mean().round(4)
    print(piv.to_string())
    print("\nAt each hash's own attack beta (mean over categories):")
    print(out[out.attack_beta].groupby("hash")[["beta", "sigma_hash", "snr_db", "changed"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
