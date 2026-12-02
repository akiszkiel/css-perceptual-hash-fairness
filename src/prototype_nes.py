"""1-image prototype of the black-box NES detection-avoidance attack.

Implements Algorithms 1-4 of Jain et al. (USENIX Security '22): attack a
64x64 grayscale copy with NES gradient estimates + sign updates, growing the
per-pixel L2 budget when the objective plateaus, then map the perturbation
back to the full RGB image (Alg. 3) and verify on the real hash.

Usage (from repo root):
    python src/prototype_nes.py --hash phash --threshold 6
    python src/prototype_nes.py --image path/to/img.JPEG --hash pdq --threshold 30
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hashes import THRESHOLDS, get_hash, resize  # noqa: E402

# Per-hash attack parameters from Sec. 5.2 of the paper.
PARAMS = {
    "phash_cont": dict(sigma=0.001, eta=0.001, mu=0.8),
    "phash": dict(sigma=0.1, eta=0.01, mu=0.0),
    "ahash": dict(sigma=0.1, eta=0.001, mu=0.0),
    "dhash": dict(sigma=0.1, eta=0.001, mu=0.0),
    "pdq": dict(sigma=0.1, eta=0.01, mu=0.0),
    # NeuralHash is not in Jain et al.; tuned with src/tune_nes.py (results/tuning/): sigma from noise
    # calibration, eta and mu from a small grid. Needed about half the L2 of the PDQ settings on 4 images.
    "neuralhash": dict(sigma=0.007, eta=0.03, mu=0.8),
}
N_SMALL = 64  # attacked image is 64x64 -> n' = 4096
EPS0 = ETA_EPS = 1 / 255
K_PLATEAU = 10
# Diversity variant (Sec. 4.2 / 5.2): random start of L2/pixel size eps_start, larger budget.
EPS0_DIV, ETA_EPS_DIV = 0.25, 0.01
EPS_START = {  # per hash, one value per threshold in THRESHOLDS[hash] (paper Sec. 5.2)
    "phash_cont": (0.0, 0.0, 0.0, 0.0),
    "ahash": (0.02, 0.03, 0.04, 0.05),
    "dhash": (0.02, 0.03, 0.04, 0.05),
    "phash": (0.04, 0.06, 0.08, 0.10),
    "pdq": (0.04, 0.06, 0.08, 0.10),
    "neuralhash": (0.04, 0.06, 0.08, 0.10),  # only used by the diversity variant; guess copied from PDQ
}
D_SAMPLES = 800


def gray_small(x: np.ndarray) -> np.ndarray:
    g = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return resize(g, N_SMALL, N_SMALL)


def grad_estimate(f, xbar, delta, sigma, rng, d=D_SAMPLES):
    """Alg. 1: NES gradient estimate with antithetic sampling and clipped noise."""
    half = rng.standard_normal((d // 2,) + xbar.shape).astype(np.float32)
    theta = np.concatenate([half, -half], axis=0)
    grad = np.zeros_like(xbar)
    base = xbar + delta
    for th in theta:
        noisy = np.clip(base + sigma * th, 0.0, 1.0)
        theta_c = noisy - base  # clipped noise sample
        grad += f(delta + theta_c) * theta_c
    return grad / (sigma * d)


def inverse_delta(x, delta_bar):
    """Alg. 3: map the 64x64 gray perturbation to a full-size RGB perturbation."""
    h, w, _ = x.shape
    dg = np.asarray(
        Image.fromarray(delta_bar.astype(np.float32), mode="F").resize((w, h), Image.BILINEAR),
        dtype=np.float32,
    )[..., None]
    mean = x.mean(axis=2, keepdims=True)
    eps = 1e-6
    neg = dg * x / np.maximum(mean, eps)
    pos = dg * (1.0 - x) / np.maximum(1.0 - mean, eps)
    delta = np.where(dg <= 0, neg, pos)
    return np.clip(x + delta, 0.0, 1.0) - x


def nes_attack(x, hash_name, threshold, seed=0, max_iters=10_000, verbose=True, diverse=False, params=None):
    """Alg. 4. Returns (delta or None, info dict).

    diverse=True switches on the paper's diversity modifications: a random non-zero
    starting perturbation and a larger perturbation budget. Default (False) is the
    plain attack used for the main experiments.

    params overrides PARAMS[hash_name] (dict with sigma, eta, mu); used by tune_nes.py.
    info["f_best"] is the largest hash distance reached on the 64x64 proxy image.
    """
    hfn, dist = get_hash(hash_name)
    p = params if params is not None else PARAMS[hash_name]
    xbar = gray_small(x)
    h_bar = hfn(xbar)
    h_full = hfn(x)

    def f_small(delta_bar):
        return dist(h_bar, hfn(np.clip(xbar + delta_bar, 0.0, 1.0)))

    # Seed from (image, attacker seed) so runs are reproducible but image-specific.
    digest = hashlib.sha256(x.tobytes() + str(seed).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))

    delta_bar = np.zeros_like(xbar)
    prev_grad = np.zeros_like(xbar)
    eps_norm, eta_eps = EPS0, ETA_EPS
    if diverse:
        eps_norm, eta_eps = EPS0_DIV, ETA_EPS_DIV
        eps_start = EPS_START[hash_name][list(THRESHOLDS[hash_name]).index(threshold)]
        if eps_start > 0:  # Eq. 8: uniform valid perturbation, scaled to L2 = eps_start * sqrt(n')
            d0 = rng.uniform(-xbar, 1.0 - xbar).astype(np.float32)
            d0 = d0 * (eps_start * np.sqrt(xbar.size) / max(np.linalg.norm(d0), 1e-12))
            delta_bar = np.clip(xbar + d0, 0.0, 1.0) - xbar
    diffs = []
    f_prev = f_small(delta_bar)
    f_best = f_prev
    n_queries = 0
    t0 = time.time()
    for t in range(max_iters):
        g = grad_estimate(f_small, xbar, delta_bar, p["sigma"], rng)
        n_queries += D_SAMPLES
        g = p["mu"] * prev_grad + (1 - p["mu"]) * g  # Alg. 2
        delta_new = delta_bar + p["eta"] * np.sign(g)
        delta_new = np.clip(xbar + delta_new, 0.0, 1.0) - xbar
        eps = eps_norm * np.sqrt(xbar.size)
        norm = np.linalg.norm(delta_new)
        if norm > eps:
            delta_new = delta_new * (eps / norm)
        prev_grad = g
        delta_bar = delta_new

        f_now = f_small(delta_bar)
        diffs.append(f_now - f_prev)
        f_prev = f_now
        f_best = max(f_best, f_now)
        if len(diffs) >= K_PLATEAU and sum(d <= 0 for d in diffs[-K_PLATEAU:]) > K_PLATEAU / 2:
            eps_norm += eta_eps

        if verbose and t % 25 == 0:
            print(f"  iter {t:4d}  f_small={f_now:.3f}  eps_norm={eps_norm:.4f}", flush=True)

        if f_now > threshold:
            delta = inverse_delta(x, delta_bar)
            if dist(h_full, hfn(x + delta)) > threshold:
                return delta, dict(
                    success=True, iters=t + 1, queries=n_queries, eps_norm=eps_norm,
                    seconds=time.time() - t0, f_best=float(f_best),
                )
    return None, dict(
        success=False, iters=max_iters, queries=n_queries, eps_norm=eps_norm,
        seconds=time.time() - t0, f_best=float(f_best),
    )


_LPIPS_NET = None


def _get_lpips():
    """Load the LPIPS network once per process."""
    global _LPIPS_NET
    if _LPIPS_NET is None:
        import lpips

        _LPIPS_NET = lpips.LPIPS(net="alex", verbose=False)
    return _LPIPS_NET


def evaluate(x, x_adv, hash_name, threshold):
    """Verify success on a uint8-quantized image and compute distortion metrics."""
    hfn, dist = get_hash(hash_name)
    x_q = np.rint(x_adv * 255).astype(np.uint8).astype(np.float32) / 255.0
    out = dict(
        dist_float=dist(hfn(x), hfn(x_adv)),
        dist_uint8=dist(hfn(x), hfn(x_q)),
        threshold=threshold,
        l2_per_pixel=float(np.sqrt(np.mean((x_adv - x) ** 2))),
    )
    out["success_uint8"] = bool(out["dist_uint8"] > threshold)
    from skimage.metrics import structural_similarity

    out["ssim"] = float(structural_similarity(x, x_q, channel_axis=2, data_range=1.0))
    try:
        import torch

        net = _get_lpips()
        to_t = lambda a: torch.from_numpy(a.transpose(2, 0, 1)[None]).float() * 2 - 1
        with torch.no_grad():
            out["lpips"] = float(net(to_t(x), to_t(x_q)).item())
    except Exception as e:  # weights download can fail offline
        out["lpips"] = None
        out["lpips_error"] = repr(e)[:200]
    return out, x_q


def load_image(path):
    if path:
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0, path
    from skimage import data

    return data.chelsea().astype(np.float32) / 255.0, "skimage.data.chelsea"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="path to an image (default: skimage chelsea)")
    ap.add_argument("--hash", default="phash", choices=list(THRESHOLDS))
    ap.add_argument("--threshold", type=float, default=None, help="default: 2nd paper threshold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=2000)
    ap.add_argument("--out-dir", default="results/prototype")
    args = ap.parse_args()

    thr = args.threshold if args.threshold is not None else THRESHOLDS[args.hash][1]
    x, src = load_image(args.image)
    print(f"image={src} shape={x.shape} hash={args.hash} T={thr}")
    delta, info = nes_attack(x, args.hash, thr, seed=args.seed, max_iters=args.max_iters)
    print("attack:", info)
    if delta is None:
        print("FAILED to evade detection")
        return 1
    x_adv = np.clip(x + delta, 0, 1)
    metrics, x_q = evaluate(x, x_adv, args.hash, thr)
    print("metrics:", json.dumps(metrics, indent=2))

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.hash}_T{thr}"
    Image.fromarray((x * 255).astype(np.uint8)).save(os.path.join(args.out_dir, f"{tag}_orig.png"))
    Image.fromarray((x_q * 255).astype(np.uint8)).save(os.path.join(args.out_dir, f"{tag}_adv.png"))
    with open(os.path.join(args.out_dir, f"{tag}.json"), "w") as fh:
        json.dump(dict(source=src, hash=args.hash, **info, **metrics), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
