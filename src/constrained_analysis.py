"""Apply Madden et al.'s realistic constraints to our attack results."""

import pandas as pd
import os
import matplotlib.pyplot as plt

# load the three category result files and stack them into one table
files = ["results/animals.csv", "results/objects.csv", "results/vehicles.csv"]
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
os.makedirs("figures", exist_ok=True)

# save the hash x category grid (results/, like the other analyses)
table.to_csv("results/constrained.csv")
print("\nsaved results/constrained.csv")

# grouped bar chart (figures/, like compare_categories.py)
ax = table.plot(kind="bar", figsize=(9, 5))
ax.set_ylabel("Realistic attack success (%)")
ax.set_xlabel("Perceptual hash")
ax.set_title("Attack success under Madden's realistic constraints")
ax.legend(title="category")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("figures/constrained.png", dpi=150)
print("saved figures/constrained.png")