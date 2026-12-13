"""Batch runner: NES detection-avoidance attack over a dataset.

For every (image, hash, threshold) it runs the attack and appends one row to a
CSV (success, queries, iterations, time, SSIM, LPIPS, L2). Re-running resumes:
rows already in the CSV are skipped.

Usage (from repo root):
    python src/run_experiment.py --per-category 20 --workers 4          # smoke test
    python src/run_experiment.py --per-category 250 --workers 4         # full run
    python src/run_experiment.py --categories animals --per-category 250 --out results/attacks/animals.csv
    python src/run_experiment.py --hashes phash pdq --threshold-idx 0 1
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hashes import HASH_NAMES, JAIN_HASHES, THRESHOLDS  # noqa: E402

FIELDS = [
    "category", "image", "hash", "threshold", "success", "iters", "queries",
    "seconds", "eps_norm", "dist_uint8", "success_uint8", "l2_per_pixel",
    "ssim", "lpips", "error",
]
KEY = ("category", "image", "hash", "threshold")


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


def run_one(cat, path, hash_name, thr, seed, max_iters, save_dir=None):
    """One attack. Never raises: failures are recorded in the row."""
    import prototype_nes as P

    row = dict(category=cat, image=os.path.basename(path), hash=hash_name, threshold=thr)
    try:
        x = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        delta, info = P.nes_attack(x, hash_name, thr, seed=seed, max_iters=max_iters, verbose=False)
        row.update({k: info[k] for k in ("iters", "queries", "seconds", "eps_norm")})
        row["success"] = bool(info["success"])
        if delta is not None:
            m, _ = P.evaluate(x, np.clip(x + delta, 0, 1), hash_name, thr)
            row.update({k: m.get(k) for k in ("dist_uint8", "success_uint8", "l2_per_pixel", "ssim", "lpips")})
            if m.get("lpips") is None:
                print(f"WARNING: LPIPS missing for {os.path.basename(path)} {hash_name} T={thr}: {m.get('lpips_error')}", flush=True)
            if save_dir:  # keep the perturbation so metrics can be recomputed without re-attacking
                os.makedirs(save_dir, exist_ok=True)
                stem = f"{cat}_{os.path.splitext(os.path.basename(path))[0]}_{hash_name}_{thr}"
                np.savez_compressed(os.path.join(save_dir, stem + ".npz"), delta=delta.astype(np.float16))
    except Exception as e:  # keep the batch alive
        row["success"] = False
        row["error"] = repr(e)[:200]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/categories")
    ap.add_argument("--out", default="results/attacks/experiment.csv")
    ap.add_argument("--per-category", type=int, default=20)
    ap.add_argument("--categories", nargs="+", default=None,
                    help="only run these category folders (default: all), e.g. --categories animals")
    ap.add_argument("--hashes", nargs="+", default=list(JAIN_HASHES), choices=HASH_NAMES)
    ap.add_argument("--threshold-idx", nargs="+", type=int, default=[0, 1],
                    help="indices into the paper's 4 thresholds per hash (default: the 2 realistic ones)")
    ap.add_argument("--max-iters", type=int, default=2000)  # paper: 10,000 (Jain Sec. 5.2); NeuralHash runs used 100
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-deltas", default=None,
                    help="directory to save each perturbation as .npz (e.g. results/deltas)")
    ap.add_argument("--allow-missing-lpips", action="store_true",
                    help="do not abort if the LPIPS network cannot be loaded")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    images = list_images(args.data_dir, args.per_category, args.categories)
    if not images:
        sys.exit(f"No images found in {args.data_dir}. Run download_data.py first.")

    if not args.allow_missing_lpips:  # fail fast instead of silently writing empty LPIPS
        try:
            import prototype_nes as P
            P._get_lpips()
        except Exception as e:
            sys.exit(f"LPIPS unavailable ({e!r}). Fix the install/weights, or pass --allow-missing-lpips.")

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["category"], r["image"], r["hash"], str(float(r["threshold"]))))

    tasks = []
    for cat, path in images:
        for h in args.hashes:
            for i in args.threshold_idx:
                thr = THRESHOLDS[h][i]
                if (cat, os.path.basename(path), h, str(float(thr))) not in done:
                    tasks.append((cat, path, h, thr))
    print(f"{len(images)} images, {len(tasks)} attacks to run ({len(done)} already done)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    from tqdm import tqdm

    with open(args.out, "a", newline="") as fh, ProcessPoolExecutor(args.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        futs = [ex.submit(run_one, c, p, h, t, args.seed, args.max_iters, args.save_deltas) for c, p, h, t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs)):
            w.writerow(f.result())
            fh.flush()


if __name__ == "__main__":
    main()
