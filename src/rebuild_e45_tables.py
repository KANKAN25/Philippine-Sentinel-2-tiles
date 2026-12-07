"""Rebuild the E4/E5 tables of one run from its saved prediction files.

Use it when a training run saved all its seeds but stopped before writing the tables
(the same tables train_e4_e5.py writes at the end). Nothing is retrained.

Usage (repo root):  python src/rebuild_e45_tables.py e45_rgb_standardise
Writes results/tables/<run>_val_{seed<N>,per_seed,summary}.csv (add --split test for test).
"""
import argparse
from pathlib import Path

from evaluate import summarize_runs

ap = argparse.ArgumentParser()
ap.add_argument("run", help="e.g. e45_rgb_standardise")
ap.add_argument("--split", default="val")
a = ap.parse_args()

files = sorted(Path("results/preds").glob(f"{a.run}_seed*_{a.split}.npz"))
if not files:
    raise SystemExit(f"no prediction files found for {a.run} ({a.split}) in results/preds")
print(f"{a.run}: {len(files)} seeds -> " + ", ".join(f.name for f in files))
per_seed, summary = summarize_runs(files)
Path("results/tables").mkdir(parents=True, exist_ok=True)
tag = f"{a.run}_{a.split}"
for _, row in per_seed.iterrows():
    row.to_frame().T.to_csv(f"results/tables/{tag}_seed{int(row['seed'])}.csv", index=False)
per_seed.to_csv(f"results/tables/{tag}_per_seed.csv", index=False)
summary.to_csv(f"results/tables/{tag}_summary.csv", index=False)
print(per_seed.round(3).to_string(index=False))
print(summary[summary["metric"] == "macro_f1"].round(3).to_string(index=False))
