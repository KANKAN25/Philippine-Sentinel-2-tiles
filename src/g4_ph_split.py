"""Spatial-block split of the Philippine labelled tiles into an adaptation pool and a test set.

Tiles that are neighbours in a scene look alike, so whole spatial blocks (default 8 x 8
tiles = 512 px = 5.1 km) go to one side only. Blocks are drawn at random several times and
the draw whose per-class share is closest to --adapt-frac is kept, so every class has
tiles on both sides. The test side is what E2/E3 and the few-shot results are scored on;
the adaptation side is where the k = 10, 25, 50 tiles per class are taken from.

Usage (from the repo root):
  python src/g4_ph_split.py --labels ph_tiles/labels.csv --out ph_tiles/ph_split.csv

Output columns: tile_file, region, label, block, split_r1 ... split_rN ("adapt" or "test").
`split` repeats split_r1. Use split_r1 for the main result and r1..rN for repeated few-shot.
Save this file, commit it, and do not regenerate it after results exist.
"""
import argparse, re
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="ph_tiles/labels.csv")
ap.add_argument("--out", default="ph_tiles/ph_split.csv")
ap.add_argument("--block-tiles", type=int, default=8, help="block side in tiles (64 px each)")
ap.add_argument("--adapt-frac", type=float, default=0.3, help="target share of each class in adapt")
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--tries", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ks", type=int, nargs="+", default=[10, 25, 50])
a = ap.parse_args()

df = pd.read_csv(a.labels)
side = 64 * a.block_tiles
rc = df["tile_file"].str.extract(r"_r(\d+)_c(\d+)").astype(int)
df["block"] = [f"{r}_{x // side}_{y // side}" for r, x, y in zip(df["region"], rc[0], rc[1])]
classes = sorted(df["label"].unique())
blocks = sorted(df["block"].unique())
bi = {b: i for i, b in enumerate(blocks)}
C = np.zeros((len(blocks), len(classes)))               # tiles per block and class
for b, l in zip(df["block"], df["label"]):
    C[bi[b], classes.index(l)] += 1
total = C.sum(0)
print(f"{len(df)} tiles | {len(blocks)} blocks of {a.block_tiles}x{a.block_tiles} tiles | {len(classes)} classes")

adapt_counts = []
for rep in range(1, a.repeats + 1):
    rng = np.random.default_rng(a.seed + rep)
    best, best_err = None, np.inf
    for _ in range(a.tries):
        m = rng.random(len(blocks)) < a.adapt_frac
        ad = C[m].sum(0)
        if (ad == 0).any() or (total - ad == 0).any():  # every class on both sides
            continue
        err = ((ad / total - a.adapt_frac) ** 2).sum()
        if err < best_err:
            best, best_err = m, err
    if best is None:
        raise SystemExit("no valid draw; raise --tries or --adapt-frac")
    df[f"split_r{rep}"] = ["adapt" if best[bi[b]] else "test" for b in df["block"]]
    adapt_counts.append(C[best].sum(0))
    # leakage check: no block appears on both sides
    both = df.groupby("block")[f"split_r{rep}"].nunique().max()
    assert both == 1, "a block is on both sides"
df["split"] = df["split_r1"]
df.to_csv(a.out, index=False)

ac = np.array(adapt_counts)
print("\nrepeat 1 (main split): tiles per class")
t = pd.DataFrame({"total": total, "adapt": ac[0], "test": total - ac[0]}, index=classes).astype(int)
print(t.to_string())
print("\nsmallest adapt count per class over all repeats, and which k are possible:")
for c, mn in zip(classes, ac.min(0)):
    print(f"  {c:22s} min adapt tiles {int(mn):3d}  ->  k possible: {[k for k in a.ks if k <= mn] or 'none'}")
print(f"\nwrote {a.out}")
