"""Joint soft-label / hard-label attack (JSHA, NES + HSJA), following Madden et al. (2024), Sec. 3.1.

Our own implementation from the paper's description, not a port of the authors' code.
  Step 1 (soft-label, <= 3000 queries): NES ascent on the hash distance until it exceeds T.
  Step 2 (hard-label, <= 2000 queries): HopSkipJump (Chen et al. 2020), which lowers the
          L2 distance to the original while keeping the hash distance above T.
Every image the attack hashes is first rounded to 8 bits and counts as one query.
Success means hash distance > T and L2 per pixel < 0.1.

Choices the paper leaves open (state these in the report):
  - step 1 optimises a low-resolution (nes_res x nes_res x 3) perturbation, upsampled
  - step 2 samples its noise at full resolution (hsja_res = 0) unless tuned otherwise
  - the HSJA probe radius is delta_frac * current distance (the original formula gives
    changes too small to survive 8-bit rounding)
  - the result is the lowest-L2 image seen by any query that exceeds T

Thresholds are in bits. NeuralHash defaults 10, 19, 28 (p about 0.1, 0.2, 0.3 of 96 bits); 10 matches
our NES runs. hashes.THRESHOLDS rounds the same p values to 5, 10, 20, 29 instead.

Usage (repo root):
    python src/jsha.py --per-category 2 --workers 2 --out /tmp/jsha_smoke.csv     # smoke test
    python src/jsha.py --per-category 100 --workers 4 --config results/jsha/config_neuralhash.json
    python src/jsha.py --summary                       # compare with the saved NES results
Re-running resumes: rows already in the output file are skipped.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hashes import get_hash  # noqa: E402
from run_experiment import list_images  # noqa: E402

TARGETS = {"neuralhash": (10, 19, 28), "pdq": (30, 70)}
L2_LIMIT = 0.1
DEFAULTS = dict(
    nes_budget=3000, hsja_budget=2000,
    nes_res=64, nes_samples=100, nes_sigma=0.02, nes_eta=0.02, nes_mu=0.5,
    hsja_res=0, hsja_samples=50, hsja_max_samples=200, delta_frac=0.1,
)
FIELDS = [
    "category", "image", "hash", "threshold", "success", "stage1_success", "stage1_iters",
    "stage1_queries", "stage1_l2", "queries", "queries_to_l2", "dist_uint8", "success_uint8",
    "l2_per_pixel", "ssim", "lpips", "seconds", "config", "error",
]
KEY = ("category", "image", "hash", "threshold")


class OutOfQueries(Exception):
    pass


def quantize(x):
    return (np.rint(np.clip(x, 0.0, 1.0) * 255.0) / 255.0).astype(np.float32)


def l2_per_pixel(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


class Oracle:
    """Counts queries, enforces the budget and remembers the best image above T."""

    def __init__(self, x, hash_name, threshold):
        self.x, self.T = x, threshold
        self.hfn, self.dfn = get_hash(hash_name)
        self.h0 = self.hfn(x)
        self.queries = 0
        self.limit = 0
        self.best, self.best_l2 = None, np.inf
        self.queries_to_l2 = None

    def dist(self, img):
        if self.queries >= self.limit:
            raise OutOfQueries
        self.queries += 1
        q = quantize(img)
        d = self.dfn(self.h0, self.hfn(q))
        if d > self.T:
            l2 = l2_per_pixel(q, self.x)
            if l2 < self.best_l2:
                self.best, self.best_l2 = q, l2
            if l2 < L2_LIMIT and self.queries_to_l2 is None:
                self.queries_to_l2 = self.queries
        return d

    def adversarial(self, img):
        return self.dist(img) > self.T


def upsample(d, shape):
    """Bilinear resize of a (res, res, 3) float array to the image shape."""
    if d.shape == shape:
        return d
    h, w = shape[:2]
    return np.stack([
        np.asarray(Image.fromarray(d[..., c].astype(np.float32), mode="F").resize((w, h), Image.BILINEAR))
        for c in range(d.shape[2])
    ], axis=-1)


def noise_shape(res, shape):
    return (res, res, shape[2]) if res else shape


def nes_stage(oracle, cfg, rng):
    """Step 1. Returns (adversarial image or None, iterations used)."""
    x = oracle.x
    shape = noise_shape(cfg["nes_res"], x.shape)
    delta = np.zeros(shape, np.float32)
    momentum = np.zeros(shape, np.float32)
    half = cfg["nes_samples"] // 2
    iters = 0
    try:
        while True:
            grad = np.zeros(shape, np.float32)
            for _ in range(half):  # antithetic pairs
                u = rng.standard_normal(shape).astype(np.float32)
                plus = oracle.dist(x + upsample(delta + cfg["nes_sigma"] * u, x.shape))
                minus = oracle.dist(x + upsample(delta - cfg["nes_sigma"] * u, x.shape))
                grad += (float(plus) - float(minus)) * u
            grad /= 2 * half * cfg["nes_sigma"]
            momentum = cfg["nes_mu"] * momentum + (1 - cfg["nes_mu"]) * grad
            delta = np.clip(delta + cfg["nes_eta"] * np.sign(momentum), -1.0, 1.0).astype(np.float32)
            iters += 1
            candidate = quantize(x + upsample(delta, x.shape))
            if oracle.adversarial(candidate):
                return candidate, iters
    except OutOfQueries:
        return oracle.best, iters  # a probe may have crossed T even if no step did


def hsja_stage(oracle, start, cfg, rng):
    """Step 2: HopSkipJump, untargeted, L2. Updates oracle.best until the budget is spent."""
    x = oracle.x
    adv = start
    shape = noise_shape(cfg["hsja_res"], x.shape)
    t = 0
    try:
        while True:
            t += 1
            # 1) binary search towards the original; `adv` side stays adversarial
            lo, hi = 0.0, 1.0
            while hi - lo > 0.01:
                mid = (lo + hi) / 2
                if oracle.adversarial((1 - mid) * x + mid * adv):
                    hi = mid
                else:
                    lo = mid
            boundary = quantize((1 - hi) * x + hi * adv)
            dist = float(np.linalg.norm(boundary - x))
            if dist == 0:
                return
            # 2) estimate the boundary normal from yes/no answers
            n = min(int(cfg["hsja_samples"] * np.sqrt(t)), cfg["hsja_max_samples"])
            radius = cfg["delta_frac"] * dist
            us, phis = [], []
            for _ in range(n):
                u = upsample(rng.standard_normal(shape).astype(np.float32), x.shape)
                u = u / np.linalg.norm(u)
                phis.append(1.0 if oracle.adversarial(boundary + radius * u) else -1.0)
                us.append(u)
            phis, us = np.array(phis, np.float32), np.stack(us)
            mean = phis.mean()
            weights = phis - mean if abs(mean) < 1 else phis  # baseline unless all agree
            grad = np.tensordot(weights, us, axes=1)
            grad /= max(np.linalg.norm(grad), 1e-12)
            # 3) step away from the boundary, halving until still adversarial
            step = dist / np.sqrt(t)
            adv = boundary
            for _ in range(10):
                candidate = quantize(boundary + step * grad)
                if oracle.adversarial(candidate):
                    adv = candidate
                    break
                step /= 2
    except OutOfQueries:
        return


def jsha_attack(x, hash_name, threshold, cfg, seed=0):
    """Returns (best adversarial image or None, info dict). x is a float image in [0, 1]."""
    t0 = time.time()
    digest = hashlib.sha256(x.tobytes() + f"{seed}:{threshold}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    oracle = Oracle(x, hash_name, threshold)
    oracle.limit = cfg["nes_budget"]
    start, iters = nes_stage(oracle, cfg, rng)
    info = dict(stage1_success=start is not None, stage1_iters=iters, stage1_queries=oracle.queries,
                stage1_l2=None if start is None else l2_per_pixel(start, x))
    if start is not None:
        oracle.limit = oracle.queries + cfg["hsja_budget"]
        hsja_stage(oracle, start, cfg, rng)
    info.update(queries=oracle.queries, queries_to_l2=oracle.queries_to_l2,
                success=oracle.best is not None and oracle.best_l2 < L2_LIMIT, seconds=time.time() - t0)
    return oracle.best, info


def config_tag(cfg):
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def run_one(cat, path, hash_name, thr, cfg, seed, save_dir=None):
    """One attack. Never raises: failures are recorded in the row."""
    row = dict(category=cat, image=os.path.basename(path), hash=hash_name, threshold=thr, config=config_tag(cfg))
    try:
        import prototype_nes as P

        x = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        adv, info = jsha_attack(x, hash_name, thr, cfg, seed)
        row.update(info)
        if adv is not None:
            m, _ = P.evaluate(x, adv, hash_name, thr)
            row.update({k: m.get(k) for k in ("dist_uint8", "success_uint8", "l2_per_pixel", "ssim", "lpips")})
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                stem = f"{cat}_{os.path.splitext(os.path.basename(path))[0]}_{hash_name}_{thr}"
                Image.fromarray(np.rint(adv * 255).astype(np.uint8)).save(os.path.join(save_dir, stem + ".png"))
    except Exception as e:  # keep the batch alive
        row["success"] = False
        row["error"] = repr(e)[:200]
    return row


def summary(out, nes_files):
    """JSHA next to the saved NES results on exactly the same images."""
    import pandas as pd

    j = pd.read_csv(out)
    j["won"] = j["success"].eq(True) & j["error"].isna()
    keys = ["hash", "threshold", "category"]
    print("JSHA success (%) = distance > T and L2 < 0.1, within 3000 + 2000 queries")
    print((100 * j.pivot_table(index=["hash", "threshold"], columns="category", values="won")).round(1))
    print("\nNumber of images:", j.groupby(keys).size().to_dict())

    n = pd.concat([pd.read_csv(f) for f in nes_files if os.path.exists(f)], ignore_index=True)
    n = n.merge(j[["category", "image", "hash", "threshold"]], on=["category", "image", "hash", "threshold"])
    if n.empty:
        print("\nNo saved NES results for these images and thresholds.")
        return
    n["won"] = n["success_uint8"].eq(True) & (n["l2_per_pixel"] < L2_LIMIT) & (n["queries"] <= 5000)
    print("\nSaved NES results on the same images, cut off at 5000 queries (%)")
    print((100 * n.pivot_table(index=["hash", "threshold"], columns="category", values="won")).round(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/categories")
    ap.add_argument("--hash", default="neuralhash", choices=list(TARGETS))
    ap.add_argument("--thresholds", nargs="+", type=int, default=None)
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--config", default=None, help="JSON written by src/tune_jsha.py")
    ap.add_argument("--out", default="results/jsha/attacks.csv")
    ap.add_argument("--save-images", default=None, help="folder for adversarial PNGs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.summary:
        summary(args.out, [f"results/attacks/{c}.csv" for c in ("animals", "objects", "vehicles")])
        return

    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config) as fh:
            cfg.update(json.load(fh))
    else:
        print("WARNING: no --config given, using untuned default settings.")
    thresholds = args.thresholds or TARGETS[args.hash]

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["hash"] == args.hash and r["config"] != config_tag(cfg):
                    sys.exit(f"{args.out} holds {args.hash} rows made with other settings. Use a new --out.")
                done.add(tuple(r[k] for k in KEY))

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tasks = [(cat, path, args.hash, thr)
             for cat, path in list_images(args.data_dir, args.per_category, args.categories)
             for thr in thresholds
             if (cat, os.path.basename(path), args.hash, str(thr)) not in done]
    print(f"{len(tasks)} attacks to run ({len(done)} rows already saved)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    from tqdm import tqdm

    with open(args.out, "a", newline="") as fh, ProcessPoolExecutor(args.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        futs = [ex.submit(run_one, c, p, h, t, cfg, args.seed, args.save_images) for c, p, h, t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs)):
            w.writerow(f.result())
            fh.flush()


if __name__ == "__main__":
    main()
