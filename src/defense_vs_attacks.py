"""Effect of the random hash-perturbation defense on the NES evasion attack.

This is the half of Madden et al. (2024, Sec. 3.3) that their paper measures but
our src/defense_analysis.py does not: what the defense does to ATTACKS (that
script only measures what it costs honest matching).

The model: the operator flips k = round(q * n_bits) random bits of every
*queried* hash before the attacker sees it; the database hashes stay clean. That
is exactly the defense in defense_analysis.py, whose flip() we import and reuse
(single source of truth -- if the defense changes there, this follows). The
attacker therefore optimises against noisy feedback. We score TRUE success on the
CLEAN hash (did the final image actually evade?) within the 5000-query budget.

If the attack still evades under the defense, the defense is useless; if success
collapses as q grows, the defense works -- and defense_analysis.py says what that
costs honest matching, so the two scripts together give the whole trade-off.

The loop in defended_attack() mirrors prototype_nes.nes_attack (diverse=False, the
plain attack used for the main experiments); the ONLY change is that f_small flips
k bits of each query hash. The reference hashes h_bar / h_full are never flipped,
and success is verified on the clean hash. The flip uses its own random stream, so
q = 0 (k = 0, no flip) reproduces the undefended attack bit-for-bit -- so q = 0 here
should match your realistic numbers in results/attacks/ (a built-in sanity check).

phash_cont is continuous (no bits to flip) and is not supported.

Usage (from repo root):
    # smoke test first (pdq is fast, needs no model files)
    python src/defense_vs_attacks.py --hashes pdq --per-category 2 --q 0 0.05
    # the real run -- NeuralHash is slow, so use your cores and caffeinate
    caffeinate -i python src/defense_vs_attacks.py \
        --hashes neuralhash pdq --q 0 0.05 0.1 --per-category 15 --workers 8
    python src/defense_vs_attacks.py --summary        # print the table
"""

import argparse
import csv
import hashlib
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hashes import THRESHOLDS, get_hash  # noqa: E402
from prototype_nes import (  # noqa: E402
    D_SAMPLES, EPS0, ETA_EPS, K_PLATEAU, PARAMS,
    grad_estimate, gray_small, inverse_delta,
)
from defense_analysis import N_BITS, flip, n_flips  # noqa: E402

FIELDS = [
    "category", "image", "hash", "threshold", "q", "flipped_bits",
    "success", "success_in_budget", "queries", "queries_to_success",
    "l2_per_pixel", "seconds", "error",
]
KEY = ("category", "image", "hash", "threshold", "q")


def defended_attack(x, hash_name, threshold, q, seed=0, budget=5000, max_iters=None):
    """NES attack with the random-flip defense on every query hash.

    Mirrors prototype_nes.nes_attack (plain variant). Returns a row dict with
    clean-hash success, queries, and whether success came within `budget` queries.
    """
    if max_iters is None:
        max_iters = math.ceil(budget / D_SAMPLES)
    hfn, dist = get_hash(hash_name)
    p = PARAMS[hash_name]
    n_bits = N_BITS[hash_name]
    k = n_flips(q, n_bits)

    xbar = gray_small(x)
    h_bar = hfn(xbar)   # clean reference (the database hash; the defense leaves it clean)
    h_full = hfn(x)     # clean reference, full resolution

    # Attack randomness is seeded exactly as in nes_attack, so with k = 0 the run is
    # identical. The defense draws from a SEPARATE stream, so turning it on never
    # perturbs the attack's own randomness.
    digest = hashlib.sha256(x.tobytes() + str(seed).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    def_rng = np.random.default_rng(int.from_bytes(digest[8:16], "little"))

    def f_small(delta_bar):
        h = hfn(np.clip(xbar + delta_bar, 0.0, 1.0))
        if k:
            h = flip(h[None, :], k, def_rng)[0]  # fresh k-bit flip, this query only
        return dist(h_bar, h)

    delta_bar = np.zeros_like(xbar)
    prev_grad = np.zeros_like(xbar)
    eps_norm = EPS0
    diffs = []
    f_prev = f_small(delta_bar)
    n_queries = 0
    t0 = time.time()
    success, queries_to_success, delta = False, None, None
    for _ in range(max_iters):
        g = grad_estimate(f_small, xbar, delta_bar, p["sigma"], rng)
        n_queries += D_SAMPLES
        g = p["mu"] * prev_grad + (1 - p["mu"]) * g
        delta_new = delta_bar + p["eta"] * np.sign(g)
        delta_new = np.clip(xbar + delta_new, 0.0, 1.0) - xbar
        eps = eps_norm * np.sqrt(xbar.size)
        norm = np.linalg.norm(delta_new)
        if norm > eps:
            delta_new = delta_new * (eps / norm)
        prev_grad = g
        delta_bar = delta_new

        f_now = f_small(delta_bar)  # attacker's stop signal -- noisy, since it is defended
        diffs.append(f_now - f_prev)
        f_prev = f_now
        if len(diffs) >= K_PLATEAU and sum(d <= 0 for d in diffs[-K_PLATEAU:]) > K_PLATEAU / 2:
            eps_norm += ETA_EPS

        if f_now > threshold:  # attacker believes it evaded
            cand = inverse_delta(x, delta_bar)
            if dist(h_full, hfn(x + cand)) > threshold:  # TRUE success, judged on the clean hash
                success, queries_to_success, delta = True, n_queries, cand
                break

    l2 = float(np.sqrt(np.mean((np.clip(x + delta, 0, 1) - x) ** 2))) if success else None
    return dict(
        hash=hash_name, threshold=threshold, q=q, flipped_bits=k,
        success=success,
        success_in_budget=bool(success and queries_to_success <= budget),
        queries=n_queries, queries_to_success=queries_to_success,
        l2_per_pixel=l2, seconds=round(time.time() - t0, 1),
    )


def list_images(root, per_category, categories=None):
    jobs = []
    for cat in sorted(os.listdir(root)):
        d = os.path.join(root, cat)
        if not os.path.isdir(d) or (categories and cat not in categories):
            continue
        files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for f in files[:per_category]:
            jobs.append((cat, os.path.join(d, f)))
    return jobs


def run_one(cat, path, hash_name, thr, q, seed, budget, max_iters):
    """One defended attack. Never raises: failures are recorded in the row."""
    row = dict(category=cat, image=os.path.basename(path), hash=hash_name, threshold=thr, q=q)
    try:
        x = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        row.update(defended_attack(x, hash_name, thr, q, seed=seed, budget=budget, max_iters=max_iters))
    except Exception as e:  # keep the batch alive
        row["success"] = False
        row["error"] = repr(e)[:200]
    return row


def summarise(path):
    import pandas as pd

    df = pd.read_csv(path)
    print(f"\n{len(df)} attacks in {path}\n")
    print("Success within budget (%), rows = hash/threshold, cols = q (share of bits flipped):")
    tbl = 100 * df.pivot_table(index=["hash", "threshold"], columns="q", values="success_in_budget")
    print(tbl.round(1))
    print("\n(q = 0 is no defense; compare it against your results/attacks/ realistic numbers.)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/categories")
    ap.add_argument("--out", default="results/defense_vs_attacks/attacks.csv")
    ap.add_argument("--per-category", type=int, default=15)
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--hashes", nargs="+", default=["neuralhash", "pdq"], choices=list(N_BITS))
    ap.add_argument("--threshold-idx", nargs="+", type=int, default=[1],
                    help="indices into the 4 thresholds per hash (default: [1], the main realistic one)")
    ap.add_argument("--q", nargs="+", type=float, default=[0.0, 0.05, 0.1],
                    help="share of hash bits the defense flips per query (q=0 is no defense)")
    ap.add_argument("--budget", type=int, default=5000, help="query budget for 'success_in_budget'")
    ap.add_argument("--max-iters", type=int, default=None,
                    help="default: ceil(budget / %d) so the run just covers the budget" % D_SAMPLES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--summary", action="store_true", help="print the summary table and exit")
    args = ap.parse_args()

    if args.summary:
        summarise(args.out)
        return

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    images = list_images(args.data_dir, args.per_category, args.categories)
    if not images:
        sys.exit(f"No images found in {args.data_dir}. Run download_data.py first.")

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["category"], r["image"], r["hash"], str(float(r["threshold"])), str(float(r["q"]))))

    tasks = []
    for cat, path in images:
        for h in args.hashes:
            for i in args.threshold_idx:
                thr = THRESHOLDS[h][i]
                for q in args.q:
                    if (cat, os.path.basename(path), h, str(float(thr)), str(float(q))) not in done:
                        tasks.append((cat, path, h, thr, q))
    print(f"{len(images)} images, {len(tasks)} defended attacks to run ({len(done)} already done)")
    if not tasks:
        print("Nothing to do. Use --summary to see results.")
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(it, **k):
            return it

    with open(args.out, "a", newline="") as fh, ProcessPoolExecutor(args.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        futs = [
            ex.submit(run_one, c, p, h, t, q, args.seed, args.budget, args.max_iters)
            for c, p, h, t, q in tasks
        ]
        for f in tqdm(as_completed(futs), total=len(futs)):
            w.writerow(f.result())
            fh.flush()

    print(f"\nsaved to {args.out}  --  now run: python src/defense_vs_attacks.py --summary")


if __name__ == "__main__":
    main()
