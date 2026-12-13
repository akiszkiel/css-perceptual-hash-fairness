"""False-positive-rate analysis, overall and per database category.

Mirrors Jain et al. Sec. 2/6 (Fig. 3): an image is flagged if its hash is within
T of ANY hash in the database. Here the "database" is the images of one content
category (animals / vehicles / objects, or all together), and the queries are the
unrelated images in data/reference_clean (assumed visually different).

Reported per (hash, threshold, database):
  fpr        fraction of reference images flagged (the paper's FPR)
  pair_rate  fraction of (query, db-image) pairs within T (less noisy; scale-free)
plus 95% Wilson intervals on fpr, and a within-category pair rate.

Usage (repo root):
    python src/fpr_analysis.py                    # the 5 Jain hashes (add --hashes neuralhash), 2 thresholds
    python src/fpr_analysis.py --threshold-idx 0 1 2 3
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hashes import HASH_NAMES, JAIN_HASHES, THRESHOLDS, get_hash  # noqa: E402


def list_dir(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def hash_all(paths, name):
    hfn, _ = get_hash(name)
    out = []
    for p in paths:
        x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        out.append(hfn(x).astype(np.float32))
    return np.stack(out)


def dist_matrix(a, b, name):
    return cdist(a, b, "euclidean" if name == "phash_cont" else "hamming") * (1 if name == "phash_cont" else a.shape[1])


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat-dir", default="data/categories")
    ap.add_argument("--ref-dir", default="data/reference_clean")
    ap.add_argument("--out", default="results/fpr/fpr.csv")
    ap.add_argument("--hashes", nargs="+", default=list(JAIN_HASHES), choices=HASH_NAMES)
    ap.add_argument("--threshold-idx", nargs="+", type=int, default=[0, 1])
    args = ap.parse_args()

    cats = {c: list_dir(os.path.join(args.cat_dir, c)) for c in sorted(os.listdir(args.cat_dir))}
    cats = {c: p for c, p in cats.items() if p}
    refs = list_dir(args.ref_dir)
    print(f"reference images: {len(refs)}; categories: { {c: len(p) for c, p in cats.items()} }")

    rows = []
    for name in args.hashes:
        print(f"hashing with {name} ...", flush=True)
        H_ref = hash_all(refs, name)
        H_cat = {c: hash_all(p, name) for c, p in cats.items()}
        dbs = dict(H_cat)
        dbs["all"] = np.concatenate(list(H_cat.values()))
        D = {db: dist_matrix(H_ref, H, name) for db, H in dbs.items()}  # (n_ref, n_db)
        W = {c: dist_matrix(H, H, name) for c, H in H_cat.items()}  # within-category
        for i in args.threshold_idx:
            T = THRESHOLDS[name][i]
            for db, M in D.items():
                flagged = int((M.min(axis=1) <= T).sum())
                lo, hi = wilson(flagged, len(M))
                row = dict(hash=name, threshold=T, database=db, db_size=M.shape[1], n_queries=len(M),
                           flagged=flagged, fpr=flagged / len(M), fpr_lo=lo, fpr_hi=hi,
                           pair_rate=float((M <= T).mean()))
                if db in W:
                    w = W[db]
                    off = ~np.eye(len(w), dtype=bool)
                    row["within_pair_rate"] = float((w[off] <= T).mean())
                rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # Merge with an existing file: hashes not recomputed now keep their saved rows, so
    # `--hashes neuralhash` adds NeuralHash without redoing (or losing) the others.
    new = df
    if os.path.exists(args.out):
        old = pd.read_csv(args.out)
        df = pd.concat([old[~old["hash"].isin(args.hashes)], new], ignore_index=True)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(new.round(4).to_string(index=False))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
