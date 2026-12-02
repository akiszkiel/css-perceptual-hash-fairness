"""Diversity experiment (Jain et al. Sec. 6, Fig. 4).

Attack the SAME image several times with different seeds and record the hash of
each modified image. If the hashes are spread out, adding modified images to the
database would not stop the attack.

Two modes per image/hash/threshold/seed:
  plain    the attack used in the main experiments, just with a different seed
  diverse  the paper's diversity variant (random start + larger budget)

Re-running resumes: rows already in the CSV are skipped. Outputs one row per attack,
including the final (uint8) hash, so distances are computed afterwards.

Usage (repo root):
    python src/run_diversity.py --n-images 10 --seeds 10 --workers 4          # diverse only
    python src/run_diversity.py --n-images 10 --seeds 10 --modes plain diverse
"""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hashes import HASH_NAMES, JAIN_HASHES, THRESHOLDS, get_hash  # noqa: E402

FIELDS = ["category", "image", "hash", "threshold", "mode", "seed", "success", "queries",
          "seconds", "l2_per_pixel", "dist_uint8", "success_uint8", "final_hash", "error"]
KEY = ("category", "image", "hash", "threshold", "mode", "seed")


def pick_images(root, n, categories):
    """n images, spread evenly over the categories (first files, so it is deterministic)."""
    cats = [c for c in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, c))]
    cats = [c for c in cats if (not categories or c in categories)]
    cats = [c for c in cats if any(f.lower().endswith((".jpg", ".jpeg", ".png")) for f in os.listdir(os.path.join(root, c)))]  # skip empty folders (e.g. people)
    out = []
    per = [n // len(cats) + (1 if i < n % len(cats) else 0) for i in range(len(cats))]
    for c, k in zip(cats, per):
        fs = sorted(f for f in os.listdir(os.path.join(root, c)) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        out += [(c, os.path.join(root, c, f)) for f in fs[:k]]
    return out


def run_one(cat, path, hash_name, thr, mode, seed, max_iters):
    import prototype_nes as P

    row = dict(category=cat, image=os.path.basename(path), hash=hash_name, threshold=thr, mode=mode, seed=seed)
    try:
        x = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        delta, info = P.nes_attack(x, hash_name, thr, seed=seed, max_iters=max_iters, verbose=False,
                                   diverse=(mode == "diverse"))
        row.update(success=bool(info["success"]), queries=info["queries"], seconds=info["seconds"])
        if delta is not None:
            x_adv = np.clip(x + delta, 0, 1)
            x_q = np.rint(x_adv * 255).astype(np.uint8).astype(np.float32) / 255.0
            hfn, dist = get_hash(hash_name)
            row["dist_uint8"] = float(dist(hfn(x), hfn(x_q)))
            row["success_uint8"] = bool(row["dist_uint8"] > thr)
            row["l2_per_pixel"] = float(np.sqrt(np.mean((x_adv - x) ** 2)))
            row["final_hash"] = json.dumps([round(float(v), 6) for v in hfn(x_q)])
    except Exception as e:
        row["success"] = False
        row["error"] = repr(e)[:200]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/categories")
    ap.add_argument("--out", default="results/diversity/diversity.csv")
    ap.add_argument("--n-images", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=10, help="attacks per image (seeds 0..S-1)")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--modes", nargs="+", default=["diverse"], choices=["plain", "diverse"])
    ap.add_argument("--hashes", nargs="+", default=list(JAIN_HASHES), choices=HASH_NAMES)
    ap.add_argument("--threshold-idx", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--max-iters", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    images = pick_images(args.data_dir, args.n_images, args.categories)
    if not images:
        sys.exit(f"No images found in {args.data_dir}. Run download_data.py first.")

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["category"], r["image"], r["hash"], str(float(r["threshold"])), r["mode"], r["seed"]))

    tasks = []
    for cat, path in images:
        for h in args.hashes:
            for i in args.threshold_idx:
                thr = THRESHOLDS[h][i]
                for mode in args.modes:
                    for seed in range(args.seeds):
                        if (cat, os.path.basename(path), h, str(float(thr)), mode, str(seed)) not in done:
                            tasks.append((cat, path, h, thr, mode, seed))
    print(f"{len(images)} images, {len(tasks)} attacks to run ({len(done)} already done)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    from tqdm import tqdm

    with open(args.out, "a", newline="") as fh, ProcessPoolExecutor(args.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        futs = [ex.submit(run_one, *t, args.max_iters) for t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs)):
            w.writerow(f.result())
            fh.flush()


if __name__ == "__main__":
    main()
