"""Apply Madden et al.'s realistic constraints (L2 per pixel < 0.1, <= 5000 queries) to our NES results.

Reads results/attacks/{animals,objects,vehicles}.csv; writes results/constrained/.
Usage (repo root):  python src/constrained_analysis.py
"""

import pandas as pd
import os
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

# load the three category result files and stack them into one table
files = ["results/attacks/animals.csv", "results/attacks/objects.csv", "results/attacks/vehicles.csv"]
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

# clean True/False column: did the attack work on the real saved image?
df["won"] = df["success_uint8"].eq(True)

print("loaded", len(df), "attacks across", df["category"].nunique(), "categories")

# --- Step 2: baseline (Jain) — success rate with NO limits ---
baseline = df["won"].mean()
print(f"Baseline success rate (no limits): {100 * baseline:.1f}%")

# --- Step 3: apply Madden's distortion limit (L2 < 0.1) ---
L2_LIMIT = 0.10
won_imperceptible = df["won"] & (df["l2_per_pixel"] < L2_LIMIT)
print(f"With distortion limit (L2 < {L2_LIMIT}): {100 * won_imperceptible.mean():.1f}%")

# --- Step 4: apply Madden's query budget (<= 5000) ---
QUERY_BUDGET = 5000
won_in_budget = df["won"] & (df["queries"] <= QUERY_BUDGET)
print(f"With query budget (<= {QUERY_BUDGET}): {100 * won_in_budget.mean():.1f}%")

# --- Step 5: BOTH constraints together (Madden's realistic case) ---
won_realistic = df["won"] & (df["l2_per_pixel"] < L2_LIMIT) & (df["queries"] <= QUERY_BUDGET)
print(f"Madden realistic (both limits): {100 * won_realistic.mean():.1f}%")

# --- Step 6: break the realistic rate down BY HASH ---
print("\nRealistic success rate by hash:")
by_hash = df.groupby("hash").apply(
    lambda g: 100 * (g["won"] & (g["l2_per_pixel"] < L2_LIMIT) & (g["queries"] <= QUERY_BUDGET)).mean(),
    include_groups=False,
)
print(by_hash.round(1))

# --- Step 7: break the realistic rate down BY CATEGORY (fairness angle) ---
print("\nRealistic success rate by category:")
by_cat = df.groupby("category").apply(
    lambda g: 100 * (g["won"] & (g["l2_per_pixel"] < L2_LIMIT) & (g["queries"] <= QUERY_BUDGET)).mean(),
    include_groups=False,
)
print(by_cat.round(1))

# --- Step 8: hash x category (does category matter WITHIN a hash?) ---
print("\nRealistic success rate by hash x category:")
df["realistic_win"] = df["won"] & (df["l2_per_pixel"] < L2_LIMIT) & (df["queries"] <= QUERY_BUDGET)
table = df.pivot_table(index="hash", columns="category", values="realistic_win", aggfunc="mean") * 100
print(table.round(1))

# --- Step 9: save outputs so they're submittable ---
os.makedirs("results/constrained", exist_ok=True)

# save the hash x category grid (results/, like the other analyses)
table.to_csv("results/constrained/constrained.csv")
print("\nsaved results/constrained/constrained.csv")

# grouped bar chart
ax = table.plot(kind="bar", figsize=(9, 5))
ax.set_ylabel("Realistic attack success (%)")
ax.set_xlabel("Perceptual hash")
ax.set_title("Attack success under Madden's realistic constraints")
ax.legend(title="category")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/constrained/constrained.png", dpi=150)
print("saved results/constrained/constrained.png")

# --- Step 10: save a readable summary of all the headline numbers ---
with open("results/constrained/constrained_summary.txt", "w") as f:
    f.write("MADDEN CONSTRAINED ANALYSIS - SUMMARY\n")
    f.write("=" * 40 + "\n\n")
    f.write(f"Attacks analyzed: {len(df)} across {df['category'].nunique()} categories\n\n")
    f.write(f"Baseline (no limits):            {100 * baseline:.1f}%\n")
    f.write(f"Distortion limit (L2 < {L2_LIMIT}):     {100 * won_imperceptible.mean():.1f}%\n")
    f.write(f"Query budget (<= {QUERY_BUDGET}):         {100 * won_in_budget.mean():.1f}%\n")
    f.write(f"Both (Madden realistic):         {100 * won_realistic.mean():.1f}%\n\n")
    f.write("By hash:\n")
    f.write(by_hash.round(1).to_string() + "\n\n")
    f.write("By category:\n")
    f.write(by_cat.round(1).to_string() + "\n\n")
    f.write("By hash x category:\n")
    f.write(table.round(1).to_string() + "\n")
print("saved results/constrained/constrained_summary.txt")

# --- Step 11: test every hash, then correct for multiple comparisons ---
print("\nPer-hash chi-square (does category affect success?):")
pvals = {}
for h in df["hash"].unique():
    tab = df[df["hash"] == h].groupby("category")["realistic_win"].value_counts().unstack(fill_value=0)
    # the test needs some wins AND some losses to be meaningful (skips pdq)
    if True not in tab.columns or tab[True].sum() < 5:
        print(f"  {h}: too few wins to test (skipped)")
        continue
    chi2, p, dof, expected = chi2_contingency(tab)
    pvals[h] = p

# Bonferroni correction: with N tests, the bar becomes 0.05 / N
threshold = 0.05 / len(pvals)
print(f"\nBonferroni threshold (0.05 / {len(pvals)} tests) = {threshold:.4f}")
for h, p in pvals.items():
    verdict = "SIGNIFICANT" if p < threshold else "not significant"
    print(f"  {h}: p = {p:.4f}  -> {verdict}")

# save the chi-square results (skipped hashes are listed with empty p)
rows = []
for h in df["hash"].unique():
    p = pvals.get(h)
    rows.append({
        "hash": h,
        "p": p,
        "bonferroni_threshold": threshold,
        "significant": (p < threshold) if p is not None else None,
        "tested": p is not None,
    })
pd.DataFrame(rows).to_csv("results/constrained/constrained_chi2.csv", index=False)
print("saved results/constrained/constrained_chi2.csv")