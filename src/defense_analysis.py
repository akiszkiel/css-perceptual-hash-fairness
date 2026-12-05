"""Cost of the random hash-perturbation defense (Madden et al. 2024, Sec. 3.3), per category.

The defense randomly inverts a q-portion of the hash bits. The paper measures its
effect on attacks; this script is our extension and measures what it costs honest
matching, and whether that cost differs between content categories. No attacks needed.

Assumptions (the paper does not specify them):
  - only the queried image's hash is flipped; database hashes stay clean;
  - exactly k = round(q * n_bits) distinct bits are flipped, drawn afresh per query.
q = 0.1, 0.2, 0.3 are the paper's values; 0.01 and 0.05 are ours. q = 0 is no defense.
phash_cont has no bits to flip and is left out.

Two costs:
  missed matches   an edited copy no longer matches its original. Computed exactly:
                   if the clean distance is d, the flipped distance is d + k - 2X with
                   X ~ Hypergeometric(n_bits, d, k). Uses the saved distances from
                   src/edit_robustness.py, plus an unedited copy ("exact_copy").
  false positives  an unrelated reference image is within T of ANY database image.
                   Estimated by simulation (--trials random flips per query).

Outputs (default results/defense/):
    missed.csv        miss probability per (hash, threshold, q, edit, category)
    missed_tests.csv  Kruskal-Wallis across categories on the per-image increase over
                      q = 0, Holm-corrected; gap = largest minus smallest category miss
                    rate under the defense, in percentage points
    fpr.csv           false-positive rate per (hash, threshold, q, database)
    defense.png       miss rate (mean over edits, larger threshold) against q

Usage (repo root):
    python src/defense_analysis.py --check                          # formula vs simulation
    python src/defense_analysis.py                                  # everything
    python src/defense_analysis.py --hashes ahash dhash phash pdq   # without NeuralHash
    python src/defense_analysis.py --skip-fpr                       # saved distances only
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, kruskal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit_robustness import CATEGORIES, holm  # noqa: E402
from fpr_analysis import hash_all, list_dir  # noqa: E402
from hashes import THRESHOLDS  # noqa: E402

N_BITS = {"ahash": 64, "dhash": 64, "phash": 64, "pdq": 256, "neuralhash": 96}
QS = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3)
MIN_GAP = 5.0  # percentage points; our cutoff for a category gap worth reporting


def n_flips(q, n_bits):
    return int(round(q * n_bits))


def match_prob(d, k, n_bits, T):
    """P(distance <= T) after flipping k random bits, for clean distances d."""
    d = np.asarray(d).astype(int)
    need = np.ceil((d + k - T) / 2).astype(int)  # match iff X >= need
    return hypergeom.sf(need - 1, n_bits, d, k)


def flip(H, k, rng):
    """Copy of the 0/1 matrix H with k distinct random bits inverted in every row."""
    out = H.copy()
    if k:
        idx = np.argsort(rng.random(H.shape), axis=1)[:, :k]
        np.put_along_axis(out, idx, 1 - np.take_along_axis(out, idx, axis=1), axis=1)
    return out


def check():
    """Compare the exact formula with brute-force flipping."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for n_bits, d, k, T in [(64, 0, 6, 5), (64, 3, 6, 7), (96, 8, 10, 10), (256, 40, 26, 70), (64, 20, 19, 30)]:
        H = np.zeros((200_000, n_bits), dtype=np.int8)
        H[:, :d] = 1  # distance d from the all-zero hash
        sim = float((flip(H, k, rng).sum(axis=1) <= T).mean())
        exact = float(match_prob(d, k, n_bits, T))
        worst = max(worst, abs(sim - exact))
        print(f"n={n_bits} d={d} k={k} T={T}: exact {exact:.4f}  simulated {sim:.4f}")
    print("OK" if worst < 0.01 else "MISMATCH", f"(largest gap {worst:.4f})")


def missed_matches(dist_df, hashes, threshold_idx):
    rows, tests = [], []
    for h in hashes:
        sub = dist_df[dist_df["hash"] == h]
        if sub.empty:
            sys.exit(f"No saved distances for {h}. Run: python src/edit_robustness.py --hashes {h}")
        exact = sub[["category", "image"]].drop_duplicates().assign(edit="exact_copy", dist=0.0)
        sub = pd.concat([exact, sub[["category", "image", "edit", "dist"]]], ignore_index=True)
        n_bits = N_BITS[h]
        for ti in threshold_idx:
            T = THRESHOLDS[h][ti]
            base = 1.0 - match_prob(sub["dist"], 0, n_bits, T)
            for q in QS:
                k = n_flips(q, n_bits)
                miss = 1.0 - match_prob(sub["dist"], k, n_bits, T)
                g = sub.assign(miss=miss, increase=miss - base)
                for edit, e in g.groupby("edit", sort=False):
                    by_cat = {c: e[e["category"] == c] for c in CATEGORIES}
                    for cat, c in by_cat.items():
                        rows.append(dict(hash=h, threshold=T, q=q, flipped_bits=k, edit=edit, category=cat,
                                         n=len(c), miss_rate=c["miss"].mean(), increase=c["increase"].mean()))
                    if k == 0:
                        continue
                    values = [c["increase"].to_numpy() for c in by_cat.values()]
                    p = np.nan  # undefined when every image changed by the same amount
                    if np.ptp(np.concatenate(values)) > 1e-12:
                        p = kruskal(*values).pvalue
                    rates = [c["miss"].mean() for c in by_cat.values()]
                    tests.append(dict(hash=h, threshold=T, q=q, edit=edit, kruskal_p=p,
                                      gap=100 * (max(rates) - min(rates))))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests["kruskal_p"].values)
    tests["significant_holm"] = tests["p_holm"] < 0.05
    return pd.DataFrame(rows), tests


def false_positives(hashes, threshold_idx, cat_dir, ref_dir, trials, seed, limit):
    cats = {c: list_dir(os.path.join(cat_dir, c))[:limit] for c in CATEGORIES}
    refs = list_dir(ref_dir)[:limit]
    rows = []
    for h in hashes:
        print(f"false positives: hashing with {h} ...", flush=True)
        n_bits = N_BITS[h]
        R = hash_all(refs, h).astype(np.int8)
        dbs = {c: hash_all(p, h) for c, p in cats.items()}
        dbs["all"] = np.concatenate([dbs[c] for c in CATEGORIES])
        thresholds = [THRESHOLDS[h][i] for i in threshold_idx]
        for q in QS:
            k = n_flips(q, n_bits)
            rng = np.random.default_rng([seed, k])
            runs = trials if k else 1
            hits = {(db, T): 0 for db in dbs for T in thresholds}
            for _ in range(runs):
                F = flip(R, k, rng).astype(np.float32)
                for db, H in dbs.items():
                    # Hamming distance between 0/1 vectors: |a| + |b| - 2 a.b
                    nearest = (F.sum(1)[:, None] + H.sum(1)[None] - 2 * F @ H.T).min(axis=1)
                    for T in thresholds:
                        hits[db, T] += int((nearest <= T).sum())
            for (db, T), count in hits.items():
                rows.append(dict(hash=h, threshold=T, q=q, flipped_bits=k, database=db,
                                 db_size=len(dbs[db]), n_queries=len(R), trials=runs,
                                 fpr=count / (runs * len(R))))
    return pd.DataFrame(rows)


def plot(missed, hashes, threshold_idx, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(hashes), figsize=(3.2 * len(hashes), 3.4), sharey=True, squeeze=False)
    for ax, h in zip(axes[0], hashes):
        T = THRESHOLDS[h][threshold_idx[-1]]
        s = missed[(missed["hash"] == h) & (missed["threshold"] == T) & (missed["edit"] != "exact_copy")]
        mean = s.groupby(["category", "q"])["miss_rate"].mean()
        for cat in CATEGORIES:
            ax.plot(mean[cat].index, 100 * mean[cat].values, marker="o", label=cat)
        ax.set_title(f"{h} (T={T})")
        ax.set_xlabel("q (share of bits flipped)")
        ax.set_ylim(0, 105)
    axes[0][0].set_ylabel("edited copies missed (%)")
    axes[0][0].legend()
    fig.suptitle("Cost of random hash perturbation (mean over benign edits)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hashes", nargs="+", default=list(N_BITS), choices=list(N_BITS))
    ap.add_argument("--threshold-idx", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--distances", default="results/edit_robustness/edit_distances.csv")
    ap.add_argument("--cat-dir", default="data/categories")
    ap.add_argument("--ref-dir", default="data/reference_clean")
    ap.add_argument("--out-dir", default="results/defense")
    ap.add_argument("--trials", type=int, default=100, help="random flips per query for false positives")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None,
                    help="false positives only: max images per folder (smoke test)")
    ap.add_argument("--skip-fpr", action="store_true")
    ap.add_argument("--check", action="store_true", help="verify the formula by simulation and exit")
    args = ap.parse_args()

    if args.check:
        check()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    missed, tests = missed_matches(pd.read_csv(args.distances), args.hashes, args.threshold_idx)
    missed.to_csv(os.path.join(args.out_dir, "missed.csv"), index=False)
    tests.to_csv(os.path.join(args.out_dir, "missed_tests.csv"), index=False)
    plot(missed, args.hashes, args.threshold_idx, os.path.join(args.out_dir, "defense.png"))

    print("\nEdited copies missed (%), mean over edits and categories:")
    edited = missed[missed["edit"] != "exact_copy"]
    print((100 * edited.pivot_table(index=["hash", "threshold"], columns="q", values="miss_rate")).round(1))
    print(f"\nSignificant category differences (Holm p<0.05): "
          f"{int(tests['significant_holm'].sum())} of {int(tests['kruskal_p'].notna().sum())} tests")
    large = tests[tests["significant_holm"] & (tests["gap"] >= MIN_GAP)]
    print(f"... of which with a miss-rate gap of at least {MIN_GAP:g} points: {len(large)}")
    if len(large):
        print(large[["hash", "threshold", "q", "edit", "gap", "p_holm"]].to_string(index=False))

    if not args.skip_fpr:
        fpr = false_positives(args.hashes, args.threshold_idx, args.cat_dir, args.ref_dir,
                              args.trials, args.seed, args.limit)
        fpr.to_csv(os.path.join(args.out_dir, "fpr.csv"), index=False)
        print("\nFalse-positive rate (%), database = all:")
        a = fpr[fpr["database"] == "all"]
        print((100 * a.pivot_table(index=["hash", "threshold"], columns="q", values="fpr")).round(2))

    print(f"\nsaved to {args.out_dir}/")


if __name__ == "__main__":
    main()
