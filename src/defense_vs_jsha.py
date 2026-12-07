"""Effect of the random hash-perturbation defense on the JSHA attack.

Companion to src/defense_vs_attacks.py (which tests NES). JSHA is the attack that
actually beats NeuralHash within the query budget, so this is the security-relevant
test of Madden's defense (Sec. 3.3): does the defense stop the attack that works?

Every JSHA query goes through Oracle.dist in src/jsha.py, so the defense needs just
ONE hook. DefendedOracle flips k = round(q * n_bits) random bits of each QUERY hash
before measuring distance -- reusing flip() from src/defense_analysis.py, the same
defense as the NES script. The reference hash h0 (the database entry) stays clean,
and TRUE success is judged on the clean hash afterwards: the attacker only ever sees
the noisy, defended readings and keeps whatever its (noisy) oracle flagged.

q = 0 (no flip) reproduces the normal JSHA run, so the q = 0 column should match
results/jsha/ -- a built-in sanity check.

Assumption (same as defense_vs_attacks.py): one defended reading per query; the
attacker does not re-query to average out the noise.

Usage (repo root -- pass the SAME tuned config your JSHA run used):
    # smoke test (small, pdq is fast; neuralhash needs the model files)
    python src/defense_vs_jsha.py --per-category 2 --q 0 0.05 --config results/jsha/config_neuralhash.json
    # the real run -- slow, use your cores and caffeinate
    caffeinate -i python src/defense_vs_jsha.py --per-category 15 --q 0 0.05 0.1 \
        --workers 8 --config results/jsha/config_neuralhash.json
    python src/defense_vs_jsha.py --summary
"""

import argparse
import csv
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jsha import (  # noqa: E402
    DEFAULTS, L2_LIMIT, TARGETS, Oracle, OutOfQueries,
    hsja_stage, l2_per_pixel, nes_stage, quantize,
)
from run_experiment import list_images  # noqa: E402
from defense_analysis import N_BITS, flip, n_flips  # noqa: E402
import json  # noqa: E402

FIELDS = [
    "category", "image", "hash", "threshold", "q", "flipped_bits", "success",
    "stage1_success", "queries", "clean_dist", "l2_per_pixel", "seconds", "error",
]
KEY = ("category", "image", "hash", "threshold", "q")


class DefendedOracle(Oracle):
    """Oracle whose every query hash has k random bits flipped (database hash stays clean)."""

    def __init__(self, x, hash_name, threshold, k, def_rng):
        super().__init__(x, hash_name, threshold)
        self.k, self.def_rng = k, def_rng

    def dist(self, img):
        if self.queries >= self.limit:
            raise OutOfQueries
        self.queries += 1
        q = quantize(img)
        hq = self.hfn(q)
        if self.k:
            hq = flip(hq[None, :], self.k, self.def_rng)[0]  # defend this query only
        d = self.dfn(self.h0, hq)
        if d > self.T:  # the attacker's noisy view of "adversarial"
            l2 = l2_per_pixel(q, self.x)
            if l2 < self.best_l2:
                self.best, self.best_l2 = q, l2
            if l2 < L2_LIMIT and self.queries_to_l2 is None:
                self.queries_to_l2 = self.queries
        return d


def jsha_attack_defended(x, hash_name, threshold, cfg, q, seed=0):
    """jsha_attack (jsha.py) with the defense in the oracle; success judged on the CLEAN hash."""
    t0 = time.time()
    digest = hashlib.sha256(x.tobytes() + f"{seed}:{threshold}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    # separate stream so q = 0 reproduces the undefended attack bit-for-bit
    def_rng = np.random.default_rng(int.from_bytes(digest[8:16], "little"))
    k = n_flips(q, N_BITS[hash_name])

    oracle = DefendedOracle(x, hash_name, threshold, k, def_rng)
    oracle.limit = cfg["nes_budget"]
    start, _ = nes_stage(oracle, cfg, rng)
    stage1 = start is not None
    if start is not None:
        oracle.limit = oracle.queries + cfg["hsja_budget"]
        hsja_stage(oracle, start, cfg, rng)

    best = oracle.best
    clean_dist, success = None, False
    if best is not None:
        clean_dist = float(oracle.dfn(oracle.h0, oracle.hfn(best)))  # h0 clean, best's hash clean
        success = clean_dist > threshold and oracle.best_l2 < L2_LIMIT
    return dict(
        hash=hash_name, threshold=threshold, q=q, flipped_bits=k,
        success=success, stage1_success=stage1, queries=oracle.queries,
        clean_dist=clean_dist,
        l2_per_pixel=(None if best is None else float(oracle.best_l2)),
        seconds=round(time.time() - t0, 1),
    )


def run_one(cat, path, hash_name, thr, cfg, q, seed):
    row = dict(category=cat, image=os.path.basename(path), hash=hash_name, threshold=thr, q=q)
    try:
        x = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        row.update(jsha_attack_defended(x, hash_name, thr, cfg, q, seed))
    except Exception as e:  # keep the batch alive
        row["success"] = False
        row["error"] = repr(e)[:200]
    return row


def summarise(path):
    import pandas as pd

    d = pd.read_csv(path)
    d["won"] = d["success"].eq(True) & d["error"].isna()
    print(f"\n{len(d)} JSHA attacks (with defense) in {path}\n")
    print("Success within budget (%), rows = hash/threshold, cols = q (share of bits flipped):")
    print((100 * d.pivot_table(index=["hash", "threshold"], columns="q", values="won")).round(1))
    print("\n(q = 0 is no defense; compare it against your results/jsha/ numbers.)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/categories")
    ap.add_argument("--hash", default="neuralhash", choices=list(TARGETS))
    ap.add_argument("--thresholds", nargs="+", type=int, default=[10])
    ap.add_argument("--q", nargs="+", type=float, default=[0.0, 0.05, 0.1])
    ap.add_argument("--per-category", type=int, default=15)
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--config", default=None, help="the same JSON your JSHA run used")
    ap.add_argument("--out", default="results/defense_vs_jsha/attacks.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.summary:
        summarise(args.out)
        return

    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config) as fh:
            cfg.update(json.load(fh))
    else:
        print("WARNING: no --config given, using untuned defaults (won't match your JSHA run).")

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["category"], r["image"], r["hash"],
                          str(int(float(r["threshold"]))), str(float(r["q"]))))

    tasks = [
        (cat, path, args.hash, thr, q)
        for cat, path in list_images(args.data_dir, args.per_category, args.categories)
        for thr in args.thresholds
        for q in args.q
        if (cat, os.path.basename(path), args.hash, str(int(thr)), str(float(q))) not in done
    ]
    print(f"{len(tasks)} defended JSHA attacks to run ({len(done)} already done)")
    if not tasks:
        print("Nothing to do. Use --summary to see results.")
        return

    os.environ.setdefault("OMP_NUM_THREADS", "1")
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
        futs = [ex.submit(run_one, c, p, h, t, cfg, q, args.seed) for c, p, h, t, q in tasks]
        for f in tqdm(as_completed(futs), total=len(futs)):
            w.writerow(f.result())
            fh.flush()

    print(f"\nsaved to {args.out}  --  now run: python src/defense_vs_jsha.py --summary")


if __name__ == "__main__":
    main()
