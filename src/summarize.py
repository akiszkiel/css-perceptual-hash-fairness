"""Summarize the NES attack results (results/attacks/*.csv): per hash/threshold (and per category) stats."""

import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", nargs="+",
                default=[f"results/attacks/{c}.csv" for c in ("animals", "objects", "vehicles")])
ap.add_argument("--by-category", action="store_true")
a = ap.parse_args()

df = pd.concat([pd.read_csv(f) for f in a.csv], ignore_index=True)
if "error" in df and df["error"].notna().any():
    print(f"WARNING: {df['error'].notna().sum()} attacks raised errors\n")
df["success"] = df["success"].astype(bool)
keys = ["hash", "threshold"] + (["category"] if a.by_category else [])
g = df.groupby(keys)
out = g.agg(n=("success", "size"), success_rate=("success", "mean"))
ok = df[df["success"]].groupby(keys)
out = out.join(ok.agg(median_queries=("queries", "median"), median_ssim=("ssim", "median"),
                      median_lpips=("lpips", "median"), median_l2=("l2_per_pixel", "median")))
print(out.round(4).to_string())
