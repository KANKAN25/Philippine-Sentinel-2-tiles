"""Rebuild the E1 result tables from the saved predictions of every seed.

Run from the repo root:  python src/rebuild_e1_tables.py
Reads results/preds/e1_smallcnn_rgb_seed<N>_val.npz and writes
results/tables/e1_val_seed<N>.csv, e1_val_per_seed.csv and e1_val_summary.csv.
Uses the same code as train_baseline.py (evaluate.summarize_runs), so the numbers match.
CIs are block-bootstrap over spatial blocks; tile-level CIs are kept for comparison.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import summarize_runs

SPLIT = "val"
files = sorted(Path("results/preds").glob(f"e1_smallcnn_rgb_seed*_{SPLIT}.npz"))
if not files:
    raise SystemExit("No prediction files found in results/preds/")

per_seed, summary = summarize_runs(files)
for _, row in per_seed.iterrows():
    row.to_frame().T.to_csv(f"results/tables/e1_{SPLIT}_seed{int(row['seed'])}.csv", index=False)
per_seed.to_csv(f"results/tables/e1_{SPLIT}_per_seed.csv", index=False)
summary.to_csv(f"results/tables/e1_{SPLIT}_summary.csv", index=False)
print(per_seed.round(3).to_string(index=False))
print(summary.round(3).to_string(index=False))
