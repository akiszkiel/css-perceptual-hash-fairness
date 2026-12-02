"""Tune the NES attack settings (sigma, eta, momentum) for one hash on held-out images.

Jain et al. chose these per hash from early experiments on a handful of images, but they
published settings only for their five hashes. For a new hash (e.g. NeuralHash) we tune them
instead of copying another hash's values. Tuning images come from data/reference_clean/, which
no reported attack result uses, so tuning does not leak into the evaluation images.

Three stages, run in order (outputs go to results/tuning/ by default):

  1. sigma    No attacks. Add Gaussian noise of several sizes to the 64x64 gray proxy that the
              attack works on and measure how far the hash moves. sigma is the noise scale for
              the gradient estimate: too small and the hash never changes (the estimate is
              pure noise), too large and the probes are far from the current image. Rule used:
              the smallest sigma whose mean hash distance reaches --target (default 2).
  2. grid     Short attacks (capped at --max-iters) over a grid of eta x momentum at the chosen
              sigma. Settings are ranked by success rate, then by how far the hash distance got
              (f_best), then by the perturbation budget used (lower eps_norm is better).
  3. confirm  Full-length attacks with the tuned settings and with the settings currently in
              prototype_nes.PARAMS, on the same images, for a side-by-side comparison.

Usage (repo root):
    python src/tune_nes.py --stage sigma
    python src/tune_nes.py --stage grid --max-iters 20 --workers 2
    python src/tune_nes.py --stage confirm --max-iters 100 --workers 2
Grid and confirm resume: rows already in the CSV are skipped.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hashes import HASH_NAMES, THRESHOLDS, get_hash  # noqa: E402


def pick_images(ref_dir, n, seed):
    files = sorted(f for f in os.listdir(ref_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    random.Random(seed).shuffle(files)
    return [os.path.join(ref_dir, f) for f in files[:n]]


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


# ---------------------------------------------------------------- stage 1 ----
def sigma_task(path, sigma, hash_name, n_samples, seed):
    import prototype_nes as P

    xbar = P.gray_small(load(path))
    hfn, dist = get_hash(hash_name)
    h = hfn(xbar)
    rng = np.random.default_rng(seed)
    d = np.array([
        dist(h, hfn(np.clip(xbar + sigma * rng.standard_normal(xbar.shape).astype(np.float32), 0.0, 1.0)))
        for _ in range(n_samples)
    ], dtype=float)
    return dict(image=os.path.basename(path), sigma=sigma, n=n_samples, mean_dist=float(d.mean()),
                frac_nonzero=float((d > 0).mean()))


def stage_sigma(a, images, out):
    tasks = [(p, s) for p in images for s in a.sigmas]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(sigma_task, p, s, a.hash, a.n_samples, a.seed) for p, s in tasks]
        for f in as_completed(futs):
            rows.append(f.result())
    write_csv(os.path.join(out, f"{a.hash}_sigma.csv"), rows)
    agg = {}
    for r in rows:
        agg.setdefault(r["sigma"], []).append((r["mean_dist"], r["frac_nonzero"]))
    print(f"\nHash distance under Gaussian noise of scale sigma ({len(images)} images x {a.n_samples} samples):")
    chosen = None
    for s in sorted(agg):
        m = float(np.mean([x[0] for x in agg[s]]))
        fz = float(np.mean([x[1] for x in agg[s]]))
        print(f"  sigma={s:<6g} mean distance={m:7.2f}   fraction of samples that moved the hash={fz:.2f}")
        if chosen is None and m >= a.target:
            chosen = s
    if chosen is None:
        chosen = max(agg)
        print(f"no sigma reached the target distance {a.target}; using the largest, {chosen}")
    print(f"chosen sigma (smallest with mean distance >= {a.target}): {chosen}")
    save_chosen(out, a.hash, sigma=chosen)


# ---------------------------------------------------------------- stage 2 ----
def attack_task(path, hash_name, thr, sigma, eta, mu, max_iters, seed, tag):
    import prototype_nes as P

    x = load(path)
    row = dict(tag=tag, image=os.path.basename(path), hash=hash_name, threshold=thr, sigma=sigma, eta=eta,
               mu=mu, max_iters=max_iters)
    t0 = time.time()
    try:
        delta, info = P.nes_attack(x, hash_name, thr, seed=seed, max_iters=max_iters, verbose=False,
                                   params=dict(sigma=sigma, eta=eta, mu=mu))
        row.update(success=bool(info["success"]), iters=info["iters"], queries=info["queries"],
                   seconds=info["seconds"], eps_norm=info["eps_norm"], f_best=info["f_best"],
                   l2_per_pixel=float(np.sqrt(np.mean(delta ** 2))) if delta is not None else "")
    except Exception as e:  # keep the batch alive
        row.update(success=False, seconds=time.time() - t0, error=repr(e)[:200])
    return row


def run_attacks(a, images, jobs, path):
    """jobs: list of (tag, sigma, eta, mu). Resumes from `path`."""
    thr = THRESHOLDS[a.hash][a.threshold_idx]
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["tag"], r["image"], float(r["sigma"]), float(r["eta"]), float(r["mu"]), int(r["max_iters"])))
    todo = [(img, j) for img in images for j in jobs
            if (j[0], os.path.basename(img), float(j[1]), float(j[2]), float(j[3]), a.max_iters) not in done]
    print(f"{len(todo)} attacks to run ({len(done)} already done), threshold {thr}, cap {a.max_iters} iterations")
    from tqdm import tqdm

    fields = ["tag", "image", "hash", "threshold", "sigma", "eta", "mu", "max_iters", "success", "iters",
              "queries", "seconds", "eps_norm", "f_best", "l2_per_pixel", "error"]
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        futs = [ex.submit(attack_task, img, a.hash, thr, j[1], j[2], j[3], a.max_iters, a.seed, j[0])
                for img, j in todo]
        for f in tqdm(as_completed(futs), total=len(futs)):
            w.writerow(f.result())
            fh.flush()
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def summarise(rows, group_keys, max_iters):
    groups = {}
    for r in rows:
        if int(r["max_iters"]) != max_iters:
            continue
        groups.setdefault(tuple(r[k] for k in group_keys), []).append(r)
    out = []
    for key, rs in groups.items():
        ok = [r for r in rs if r["success"] in ("True", True)]
        fnum = lambda k, sub=rs: [float(r[k]) for r in sub if r.get(k) not in ("", None)]
        out.append(dict(zip(group_keys, key),
                        n=len(rs), success_rate=len(ok) / len(rs),
                        mean_f_best=float(np.mean(fnum("f_best"))) if fnum("f_best") else float("nan"),
                        mean_eps_norm=float(np.mean(fnum("eps_norm"))) if fnum("eps_norm") else float("nan"),
                        median_queries_success=float(np.median(fnum("queries", ok))) if ok else float("nan"),
                        mean_l2_success=float(np.mean(fnum("l2_per_pixel", ok))) if ok else float("nan"),
                        errors=sum(1 for r in rs if r.get("error"))))
    return out


def stage_grid(a, images, out):
    sigma = a.sigma if a.sigma is not None else load_chosen(out, a.hash)["sigma"]
    jobs = [(f"grid", sigma, eta, mu) for eta in a.etas for mu in a.mus]
    rows = run_attacks(a, images, jobs, os.path.join(out, f"{a.hash}_grid.csv"))
    summ = summarise(rows, ("sigma", "eta", "mu"), a.max_iters)
    # rank: success rate (high), distance reached (high), perturbation budget used (low)
    summ.sort(key=lambda r: (-r["success_rate"], -r["mean_f_best"], r["mean_eps_norm"]))
    write_csv(os.path.join(out, f"{a.hash}_grid_summary.csv"), summ)
    print(f"\nGrid at sigma={sigma} (cap {a.max_iters} iterations, {len(images)} images), best first:")
    for r in summ:
        print(f"  eta={r['eta']:<6} mu={r['mu']:<4} success={r['success_rate']:.2f}  f_best={r['mean_f_best']:.1f}  "
              f"eps_norm={r['mean_eps_norm']:.3f}  errors={r['errors']}")
    best = summ[0]
    print(f"best: sigma={sigma} eta={best['eta']} mu={best['mu']}")
    save_chosen(out, a.hash, sigma=float(sigma), eta=float(best["eta"]), mu=float(best["mu"]))


# ---------------------------------------------------------------- stage 3 ----
def stage_confirm(a, images, out):
    import prototype_nes as P

    ch = load_chosen(out, a.hash)
    if "eta" not in ch:
        sys.exit("run --stage grid first (no tuned eta/mu saved)")
    d = P.PARAMS[a.hash]
    jobs = [("tuned", ch["sigma"], ch["eta"], ch["mu"]), ("current_default", d["sigma"], d["eta"], d["mu"])]
    rows = run_attacks(a, images, jobs, os.path.join(out, f"{a.hash}_confirm.csv"))
    summ = summarise(rows, ("tag", "sigma", "eta", "mu"), a.max_iters)
    write_csv(os.path.join(out, f"{a.hash}_confirm_summary.csv"), summ)
    print(f"\nConfirmation, full attacks capped at {a.max_iters} iterations on {len(images)} images:")
    for r in summ:
        print(f"  {r['tag']:<16} sigma={r['sigma']} eta={r['eta']} mu={r['mu']}  success={r['success_rate']:.2f}  "
              f"median queries (successes)={r['median_queries_success']:.0f}  mean L2/pixel={r['mean_l2_success']:.3f}")


# ----------------------------------------------------------------- utils ----
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_chosen(out, hash_name, **kw):
    p = os.path.join(out, f"{hash_name}_chosen.json")
    cur = json.load(open(p)) if os.path.exists(p) else {}
    cur.update(kw)
    json.dump(cur, open(p, "w"), indent=2)
    print(f"saved {p}: {cur}")


def load_chosen(out, hash_name):
    p = os.path.join(out, f"{hash_name}_chosen.json")
    if not os.path.exists(p):
        sys.exit(f"{p} not found; run the earlier stage first (or pass --sigma)")
    return json.load(open(p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["sigma", "grid", "confirm"])
    ap.add_argument("--hash", default="neuralhash", choices=HASH_NAMES)
    ap.add_argument("--threshold-idx", type=int, default=1, help="index into THRESHOLDS[hash] (default: 2nd)")
    ap.add_argument("--ref-dir", default="data/reference_clean")
    ap.add_argument("--n-images", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", default="results/tuning")
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.3])
    ap.add_argument("--n-samples", type=int, default=100, help="noise samples per image and sigma (stage sigma)")
    ap.add_argument("--target", type=float, default=2.0, help="mean hash distance sigma should reach (stage sigma)")
    ap.add_argument("--sigma", type=float, default=None, help="override the sigma chosen by stage sigma")
    ap.add_argument("--etas", nargs="+", type=float, default=[0.003, 0.01, 0.03])
    ap.add_argument("--mus", nargs="+", type=float, default=[0.0, 0.8])
    ap.add_argument("--max-iters", type=int, default=20, help="iteration cap per attack (grid: ~20, confirm: ~100)")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    images = pick_images(a.ref_dir, a.n_images, a.seed)
    print(f"tuning {a.hash} on {len(images)} images from {a.ref_dir}: {[os.path.basename(p) for p in images]}")
    {"sigma": stage_sigma, "grid": stage_grid, "confirm": stage_confirm}[a.stage](a, images, a.out_dir)


if __name__ == "__main__":
    main()
