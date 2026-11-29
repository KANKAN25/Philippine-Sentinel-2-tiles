"""Class counts per split, from the real split file.

Run from the repo root:  python make_class_counts.py
Reads   data_card/splits.csv  (columns path,label,block,split)
Writes  results/figures/class_counts.png  (300 dpi)
        results/figures/class_counts.csv  (the numbers behind the chart)
Prints  the counts, the imbalance ratio (largest / smallest class) per split,
        and how many spatial blocks each split has.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SPLITS = ["train", "val", "test"]
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}  # validated categorical slots 1-3
TEXT, GRID = "#333333", "#e6e6e6"

df = pd.read_csv("data_card/splits.csv")
counts = (df.groupby(["label", "split"]).size().unstack(fill_value=0)
            .reindex(columns=SPLITS, fill_value=0))
counts["total"] = counts[SPLITS].sum(axis=1)
counts = counts.sort_values("total")  # largest class at the top of the chart

out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
counts.to_csv(out / "class_counts.csv")

fig, ax = plt.subplots(figsize=(8, 5))
left = pd.Series(0, index=counts.index)
for s in SPLITS:
    ax.barh(counts.index, counts[s], left=left, color=COLORS[s], label=s,
            edgecolor="white", linewidth=2, height=0.7)
    left += counts[s]
for i, total in enumerate(counts["total"]):
    ax.text(total + counts["total"].max() * 0.01, i, f"{total:,}", va="center", fontsize=8, color=TEXT)

ax.set_xlabel("Number of tiles", color=TEXT)
ax.set_xlim(0, counts["total"].max() * 1.12)
ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(colors=TEXT, labelsize=9)
ax.legend(title="Split", frameon=False, loc="lower right", fontsize=8, title_fontsize=8)
ax.set_title(f"EuroSAT RGB: tiles per class and split (n = {len(df):,})", color=TEXT, fontsize=11)
fig.tight_layout()
fig.savefig(out / "class_counts.png", dpi=300)

print(counts.to_string())
print("\nImbalance ratio (largest class / smallest class):")
for s in SPLITS + ["total"]:
    c = counts[s]
    print(f"  {s:5s}: {c.max() / c.min():.2f}  ({c.idxmax()} {c.max()} vs {c.idxmin()} {c.min()})")
if "block" in df.columns:
    print("\nSpatial blocks per split:", df.groupby("split")["block"].nunique().reindex(SPLITS).to_dict())
    shared = df.groupby("block")["split"].nunique()
    print("Blocks appearing in more than one split:", int((shared > 1).sum()))
print(f"\nSaved {out / 'class_counts.png'} and {out / 'class_counts.csv'}")
