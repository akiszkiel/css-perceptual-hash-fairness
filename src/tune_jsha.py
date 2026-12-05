"""Tune the JSHA settings on images that are NOT used in the final run (data/reference_clean).

Stages, run in this order (repo root):
    python src/tune_jsha.py --stage nes       # step 1: samples, sigma, step size
    python src/tune_jsha.py --stage hsja      # step 2: probe radius, samples, noise resolution
    python src/tune_jsha.py --stage confirm   # chosen settings on other images

`nes` and `hsja` write their winner to results/jsha/config_<hash>.json, which
src/jsha.py reads with --config. Selection rules:
    nes    highest step-1 success rate, then lowest median L2
    hsja   highest final success rate (L2 < 0.1), then lowest median L2
"""

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fpr_analysis import list_dir  # noqa: E402
from jsha import DEFAULTS, TARGETS, run_one  # noqa: E402

GRIDS = {
    "nes": dict(nes_samples=[50, 100, 200], nes_sigma=[0.01, 0.03], nes_eta=[0.01, 0.03]),
    "hsja": dict(delta_frac=[0.03, 0.1, 0.3], hsja_samples=[25, 50], hsja_res=[0, 64]),
}


def evaluate(ex, paths, hash_name, threshold, cfg):
    futs = [ex.submit(run_one, "tune", p, hash_name, threshold, cfg, 0) for p in paths]
    rows = pd.DataFrame([f.result() for f in futs])
    # these columns are absent when no attack found an image above T
    for col in ("stage1_l2", "l2_per_pixel"):
        if col not in rows:
            rows[col] = np.nan
    if "error" in rows and rows["error"].notna().any():
        sys.exit(f"Attack failed: {rows['error'].dropna().iloc[0]}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["nes", "hsja", "confirm"])
    ap.add_argument("--hash", default="neuralhash", choices=list(TARGETS))
    ap.add_argument("--threshold", type=int, default=None, help="bits (default: the smallest target)")
    ap.add_argument("--images", type=int, default=6, help="tuning images")
    ap.add_argument("--confirm-images", type=int, default=20)
    ap.add_argument("--ref-dir", default="data/reference_clean")
    ap.add_argument("--out-dir", default="results/jsha")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(args.out_dir, exist_ok=True)
    T = args.threshold if args.threshold is not None else TARGETS[args.hash][0]
    cfg_path = os.path.join(args.out_dir, f"config_{args.hash}.json")
    cfg = dict(DEFAULTS)
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            cfg.update(json.load(fh))
    elif args.stage != "nes":
        sys.exit("Run --stage nes first.")

    refs = list_dir(args.ref_dir)
    # confirmation images are taken from further down the list, so they never overlap
    paths = refs[100:100 + args.confirm_images] if args.stage == "confirm" else refs[:args.images]

    with ProcessPoolExecutor(args.workers) as ex:
        if args.stage == "confirm":
            rows = evaluate(ex, paths, args.hash, T, cfg)
            rows.to_csv(os.path.join(args.out_dir, f"tune_{args.hash}_confirm_T{T}.csv"), index=False)
            print(f"{len(rows)} new images, T = {T}")
            print(f"step 1 success: {100 * rows['stage1_success'].mean():.0f}%")
            print(f"final success (L2 < 0.1): {100 * rows['success'].mean():.0f}%")
            print(f"median L2 after step 1: {rows['stage1_l2'].median():.4f}")
            print(f"median L2 after step 2: {rows['l2_per_pixel'].median():.4f}")
            print(f"max queries used: {rows['queries'].max()}")
            return

        grid = GRIDS[args.stage]
        results = []
        for values in itertools.product(*grid.values()):
            trial = dict(cfg, **dict(zip(grid, values)))
            if args.stage == "nes":
                trial["hsja_budget"] = 0  # step 1 only
            rows = evaluate(ex, paths, args.hash, T, trial)
            nes = args.stage == "nes"
            l2 = rows["stage1_l2" if nes else "l2_per_pixel"].astype(float)
            res = dict(zip(grid, values),
                       success_rate=rows["stage1_success" if nes else "success"].mean(),
                       median_l2=l2.median(), median_queries=rows["queries"].median(),
                       seconds=rows["seconds"].mean())
            results.append(res)
            print({k: (round(float(v), 4)) for k, v in res.items()}, flush=True)
            pd.DataFrame(results).to_csv(os.path.join(args.out_dir, f"tune_{args.hash}_{args.stage}.csv"), index=False)

    table = pd.DataFrame(results).sort_values(["success_rate", "median_l2"], ascending=[False, True])
    best = table.iloc[0]
    if best["success_rate"] == 0:
        sys.exit("No setting succeeded on any image; config not changed.")
    for k, values in grid.items():
        cfg[k] = type(values[-1])(best[k])
    with open(cfg_path, "w") as fh:
        json.dump(cfg, fh, indent=2)
    print("\nBest settings:")
    print(table.head(5).to_string(index=False))
    print(f"\nsaved {cfg_path}")


if __name__ == "__main__":
    main()
