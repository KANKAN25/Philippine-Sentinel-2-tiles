"""E7: region-to-region adaptation between Cebu (CEB) and Luzon (CLZ).

For each target region T and seed s (1-5), the E1 model of seed s is scored on T's test tiles
(split_r1) after four treatments:
  zero-shot     no adaptation (E2 predictions)
  cross-region  fine-tuned on all adapt tiles of the OTHER region
  same-region   fine-tuned on all adapt tiles of T
  both regions  fine-tuned on all 209 adapt tiles (= E6 "full", k = all)
Training is E6 "full" (all layers, BN frozen, lr 1e-4, 150 steps, batch 16, class-balanced).
Settings are fixed in E6_E7_hypotheses.md. Run src/e6_fewshot.py first (E7 reuses its k = all
predictions). Usage (from the repo root):  python src/e7_region.py
Writes results/preds/e7_*.npz, results/tables/e7_*.csv, results/figures/e7_*.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fewshot import (CLASSES, PH_CLASSES, COLS, f1v, load_split, fine_tune, predict,
                     boot_reps, ci)

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="models")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--n-boot", type=int, default=2000)
a = ap.parse_args()

PREDS, TABLES, FIGS = Path("results/preds"), Path("results/tables"), Path("results/figures")
df, X, Y = load_split()
region = df["region"].to_numpy()
test = np.flatnonzero(df["split_r1"] == "test")
adapt = {r: np.flatnonzero((df["split_r1"] == "adapt") & (region == r)) for r in ("CEB", "CLZ")}
other = {"CEB": "CLZ", "CLZ": "CEB"}
ARMS = ["zero-shot", "cross-region", "same-region", "both regions"]

# adapt tiles per region and class (reported in the paper)
ad_counts = pd.crosstab(df.loc[df["split_r1"] == "adapt", "label"], df.loc[df["split_r1"] == "adapt", "region"])
ad_counts.loc["total"] = ad_counts.sum()
ad_counts.to_csv(TABLES / "e7_adapt_tiles_per_region.csv")

# models adapted on one region, predicting ALL test tiles (both regions), saved once
ft_pred = {}                                    # adapt region -> tiles x seeds
for src in ("CEB", "CLZ"):
    cols = []
    for s in a.seeds:
        out = PREDS / f"e7_adapt{src}_seed{s}.npz"
        if out.exists():
            z = np.load(out)
            assert list(z["tile_file"]) == list(df["tile_file"].iloc[test])
            cols.append(z["y_pred"])
            continue
        m = fine_tune(Path(a.models) / f"e1_smallcnn_rgb_seed{s}.keras", X[adapt[src]], Y[adapt[src]], "full", seed=s)
        probs = predict(m, X[test])
        np.savez(out, y_true=Y[test], y_pred=probs.argmax(1), probs=probs, classes=np.array(CLASSES),
                 tile_file=df["tile_file"].iloc[test].to_numpy(str), block=df["block"].iloc[test].to_numpy(str),
                 region=region[test].astype(str), train_tiles=df["tile_file"].iloc[adapt[src]].to_numpy(str))
        print(f"adapt {src} seed {s}: {len(adapt[src])} tiles")
        cols.append(probs.argmax(1))
    ft_pred[src] = np.stack(cols, 1)

zs = np.stack([np.load(PREDS / f"e2_ph_seed{s}.npz")["y_pred"] for s in a.seeds], 1)
both = np.stack([np.load(PREDS / f"e6_full_kall_seed{s}.npz")["y_pred"] for s in a.seeds], 1)

rows, summ, comps = [], [], []
for T in ("CEB", "CLZ"):
    m = region[test] == T
    yT, bT = Y[test][m], df["block"].to_numpy()[test][m]
    arms = {"zero-shot": zs[m], "cross-region": ft_pred[other[T]][m],
            "same-region": ft_pred[T][m], "both regions": both[m]}
    n_tr = {"zero-shot": 0, "cross-region": len(adapt[other[T]]), "same-region": len(adapt[T]),
            "both regions": len(adapt["CEB"]) + len(adapt["CLZ"])}
    per = {}
    for arm, st in arms.items():
        per[arm] = []
        for j, s in enumerate(a.seeds):
            v = f1v(yT, st[:, j])
            per[arm].append(v[0])
            rows.append({"target": T, "arm": arm, "adapt_region": {"zero-shot": "-", "cross-region": other[T],
                         "same-region": T, "both regions": "CEB+CLZ"}[arm], "n_train": n_tr[arm], "seed": s,
                         **dict(zip(COLS, v))})
        per[arm] = np.array(per[arm])
    R = boot_reps(yT, arms, bT, n_boot=a.n_boot, seed={"CEB": 10, "CLZ": 11}[T])
    for arm in ARMS:
        lo, hi = ci(R[arm])
        summ.append({"target": T, "arm": arm, "n_train": n_tr[arm], "n_test": int(m.sum()),
                     "n_test_blocks": len(np.unique(bT)), "macro_f1_mean": per[arm].mean(),
                     "macro_f1_sd": per[arm].std(ddof=1), "ci_low": lo[0], "ci_high": hi[0],
                     **{f"f1_{c}": np.mean([f1v(yT, arms[arm][:, j])[i + 1] for j in range(len(a.seeds))])
                        for i, c in enumerate(PH_CLASSES)}})
    for x_arm, y_arm in (("cross-region", "zero-shot"), ("same-region", "cross-region"),
                         ("both regions", "same-region"), ("same-region", "zero-shot")):
        d = per[x_arm] - per[y_arm]
        lo, hi = ci(R[x_arm] - R[y_arm])
        comps.append({"target": T, "comparison": f"{x_arm} - {y_arm}", "diff": d.mean(),
                      "ci_low": lo[0], "ci_high": hi[0], "paired_t_p": stats.ttest_rel(per[x_arm], per[y_arm]).pvalue,
                      "supported": (lo[0] > 0 or hi[0] < 0) and abs(d.mean()) > max(per[x_arm].std(ddof=1), per[y_arm].std(ddof=1))})

per_seed = pd.DataFrame(rows); per_seed.to_csv(TABLES / "e7_per_seed.csv", index=False)
summary = pd.DataFrame(summ); summary.to_csv(TABLES / "e7_summary.csv", index=False)
comps = pd.DataFrame(comps); comps.to_csv(TABLES / "e7_comparisons.csv", index=False)
Path("runs/e7_meta.json").write_text(json.dumps({
    "seeds": a.seeds, "split": "split_r1", "n_boot": a.n_boot,
    "adapt_tiles": {r: int(len(v)) for r, v in adapt.items()},
    "training": "same as E6 'full' (see runs/e6_meta.json)"}, indent=2))

# ---- figure: grouped bars per target region ------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"zero-shot": "#b9b9b9", "cross-region": "#f47230", "same-region": "#257de0", "both regions": "#1b4f8a"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.2, 3.8))
w = 0.2
for i, T in enumerate(("CEB", "CLZ")):
    for j, arm in enumerate(ARMS):
        r = summary[(summary["target"] == T) & (summary["arm"] == arm)].iloc[0]
        x = i + (j - 1.5) * w
        ax.bar(x, r["macro_f1_mean"], w * 0.92, color=COL[arm], label=arm if i == 0 else None, zorder=2)
        ax.errorbar(x, r["macro_f1_mean"], yerr=[[r["macro_f1_mean"] - r["ci_low"]], [r["ci_high"] - r["macro_f1_mean"]]],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
        v = per_seed[(per_seed["target"] == T) & (per_seed["arm"] == arm)]["macro_f1"]
        ax.scatter(np.full(len(v), x), v, s=5, color=INK, zorder=4)
names = {"CEB": "Cebu", "CLZ": "Luzon (CLZ)"}
ax.set_xticks([0, 1], [f"test on {names[T]}\n(n={int((region[test] == T).sum())} tiles)" for T in ("CEB", "CLZ")])
ax.set_ylabel("PH test macro-F1 (7 classes)")
ax.set_ylim(0, 1)
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0))
ax.set_title("E7: adapting on one Philippine region, testing on the other\n"
             f"adapt tiles: CEB {len(adapt['CEB'])}, CLZ {len(adapt['CLZ'])}; mean of 5 seeds; bars: 95% block-bootstrap CI",
             fontsize=9, loc="left", pad=24)
fig.tight_layout()
fig.savefig(FIGS / "e7_region_to_region.png", dpi=200)
plt.close(fig)
summary.to_csv(FIGS / "e7_region_to_region.csv", index=False)

pd.set_option("display.width", 200)
print(ad_counts.to_string())
print(summary[["target", "arm", "n_train", "n_test", "macro_f1_mean", "macro_f1_sd", "ci_low", "ci_high"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(comps.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(summary[["target", "arm"] + [f"f1_{c}" for c in PH_CLASSES]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
