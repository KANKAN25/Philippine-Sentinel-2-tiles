"""E2: zero-shot transfer of the E1 RGB SmallCNN (5 seeds) to the Philippine test tiles.

Test set: ph_tiles/ph_split.csv rows with split_r1 == "test" (adapt tiles are never read).
Scoring (shared with E3): 10-way argmax, then Pasture -> HerbaceousVegetation and
PermanentCrop -> AnnualCrop; a Highway prediction stays Highway and counts as wrong.
Macro-F1 over the 7 PH classes (explicit class list in f1_vector) is the primary metric.
The EuroSAT val predictions of E1 are mapped the same way for the source side.

Usage (from the repo root):  python src/e2_ph_eval.py
Writes results/preds/e2_ph_seed*.npz, results/tables/e2_per_seed.csv,
results/tables/e2_summary.csv, results/tables/e2_notes.md and results/figures/e2_*.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from evaluate import f1_vector
import warnings
warnings.filterwarnings("ignore", "Mean of empty slice")  # resamples with no tile of a class; NaN-skipped by design

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="ph_tiles/ph_split.csv")
ap.add_argument("--tiles", default="ph_tiles")
ap.add_argument("--models", default="models")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--repredict", action="store_true", help="ignore saved e2 preds and predict again")
a = ap.parse_args()

PREDS, TABLES, FIGS = Path("results/preds"), Path("results/tables"), Path("results/figures")
for p in (PREDS, TABLES, FIGS):
    p.mkdir(parents=True, exist_ok=True)

# ---- classes and the mapping ---------------------------------------------------------
src0 = np.load(PREDS / f"e1_smallcnn_rgb_seed{a.seeds[0]}_val.npz")
CLASSES = [str(c) for c in src0["classes"]]                        # 10 EuroSAT classes
PH_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Industrial",
              "Residential", "River", "SeaLake"]
LABELS = [CLASSES.index(c) for c in PH_CLASSES]                    # explicit class list
MAP = np.arange(len(CLASSES))
MAP[CLASSES.index("Pasture")] = CLASSES.index("HerbaceousVegetation")
MAP[CLASSES.index("PermanentCrop")] = CLASSES.index("AnnualCrop")  # Highway maps to itself
K = len(CLASSES)
f1v = lambda yt, yp: f1_vector(yt, yp, K, labels=LABELS)           # [macro, 7 per-class]
COLS = ["macro_f1"] + [f"f1_{c}" for c in PH_CLASSES]

# ---- PH test tiles -----------------------------------------------------------------
split = pd.read_csv(a.split)
test = split[split["split_r1"] == "test"].sort_values("tile_file").reset_index(drop=True)
assert set(test["label"]) == set(PH_CLASSES)
y_ph = np.array([CLASSES.index(l) for l in test["label"]], dtype=np.int64)
ph_blocks = test["block"].to_numpy()
regions = test["region"].to_numpy()


def load_images():
    x = np.stack([np.asarray(Image.open(Path(a.tiles) / p).convert("RGB"), dtype=np.float32)
                  for p in test["path"]])                           # 0-255, model rescales
    assert x.shape[1:] == (64, 64, 3), x.shape
    return x


x_ph = None
ph_pred = {}                                                        # seed -> raw 10-way argmax
for s in a.seeds:
    out = PREDS / f"e2_ph_seed{s}.npz"
    if out.exists() and not a.repredict:
        z = np.load(out)
        assert list(z["tile_file"]) == list(test["tile_file"]), f"{out}: tile order differs"
        ph_pred[s] = z["y_pred"]
        continue
    import keras
    if x_ph is None:
        x_ph = load_images()
    model = keras.models.load_model(Path(a.models) / f"e1_smallcnn_rgb_seed{s}.keras")
    probs = model.predict(x_ph, batch_size=256, verbose=0)
    assert probs.shape[1] == K
    ph_pred[s] = probs.argmax(1)
    np.savez(out, y_true=y_ph, y_pred=ph_pred[s], y_pred_mapped=MAP[ph_pred[s]], probs=probs,
             classes=np.array(CLASSES), ph_classes=np.array(PH_CLASSES),
             tile_file=test["tile_file"].to_numpy(str), path=test["path"].to_numpy(str),
             region=regions.astype(str), block=ph_blocks.astype(str))
    print(f"seed {s}: predicted {len(test)} PH test tiles -> {out}")

# ---- EuroSAT val (source side), same mapping ---------------------------------------
src = {s: np.load(PREDS / f"e1_smallcnn_rgb_seed{s}_val.npz") for s in a.seeds}
y_src_raw, src_blocks = src[a.seeds[0]]["y_true"].astype(np.int64), src[a.seeds[0]]["block"]
for s in a.seeds:
    assert np.array_equal(src[s]["y_true"], y_src_raw) and np.array_equal(src[s]["block"], src_blocks)
y_src = MAP[y_src_raw]
src_pred = {s: MAP[src[s]["y_pred"].astype(np.int64)] for s in a.seeds}
not_hw = y_src_raw != CLASSES.index("Highway")                     # sensitivity only

# ---- per seed ------------------------------------------------------------------------
rows = []
for s in a.seeds:
    pm = MAP[ph_pred[s]]
    ph, sr = f1v(y_ph, pm), f1v(y_src, src_pred[s])
    row = {"seed": s, "ph_macro_f1": ph[0], "src_macro_f1": sr[0], "drop": sr[0] - ph[0]}
    row.update({f"ph_{c}": v for c, v in zip(COLS[1:], ph[1:])})
    row.update({f"src_{c}": v for c, v in zip(COLS[1:], sr[1:])})
    for r in ("CEB", "CLZ"):
        m = regions == r
        row[f"ph_macro_f1_{r}"] = f1v(y_ph[m], pm[m])[0]
    row["ph_highway_pred_share"] = np.mean(ph_pred[s] == CLASSES.index("Highway"))
    row["src_macro_f1_no_highway_true"] = f1v(y_src[not_hw], src_pred[s][not_hw])[0]
    rows.append(row)
per_seed = pd.DataFrame(rows)
per_seed.to_csv(TABLES / "e2_per_seed.csv", index=False)

# ---- block bootstrap of the seed-mean -------------------------------------------------
def members_of(blocks):
    _, inv = np.unique(blocks, return_inverse=True)
    return [np.flatnonzero(inv == b) for b in range(inv.max() + 1)]


def block_reps(y_true, preds, blocks, seed):
    """n_boot x 8 replicates of the seed-mean [macro, per-class] (blocks resampled once
    per replicate and shared by all seeds)."""
    mem, rng, out = members_of(blocks), np.random.default_rng(seed), []
    for _ in range(a.n_boot):
        idx = np.concatenate([mem[b] for b in rng.choice(len(mem), len(mem), replace=True)])
        out.append(f1v(y_true[idx], preds[idx]))
    return np.asarray(out)


ph_stack = np.stack([MAP[ph_pred[s]] for s in a.seeds], 1)          # tiles x seeds
src_stack = np.stack([src_pred[s] for s in a.seeds], 1)
R_ph = block_reps(y_ph, ph_stack, ph_blocks, seed=0)
R_src = block_reps(y_src, src_stack, src_blocks, seed=1)            # independent resampling
R_drop = R_src - R_ph
R_reg = {r: block_reps(y_ph[regions == r], ph_stack[regions == r], ph_blocks[regions == r], seed=2 + i)
         for i, r in enumerate(("CEB", "CLZ"))}

ci = lambda R: np.nanpercentile(R, [2.5, 97.5], axis=0)
nvalid = lambda R: np.sum(~np.isnan(R), axis=0)
summ = []


def add(metric, vals, R, j, n_tiles, n_blocks, side):
    lo, hi = ci(R)
    summ.append({"metric": metric, "side": side, "mean": np.mean(vals), "sd": np.std(vals, ddof=1),
                 "n_seeds": len(vals), "block_ci_low": lo[j], "block_ci_high": hi[j],
                 "block_boot_n_valid": nvalid(R)[j], "n_tiles": n_tiles, "n_blocks": n_blocks})


nb = lambda b: len(np.unique(b))
for j, c in enumerate(COLS):
    add(f"ph_{c}", per_seed[f"ph_{c}" if j else "ph_macro_f1"], R_ph, j, len(y_ph), nb(ph_blocks), "PH test")
for j, c in enumerate(COLS):
    add(f"src_{c}", per_seed[f"src_{c}" if j else "src_macro_f1"], R_src, j, len(y_src), nb(src_blocks), "EuroSAT val")
for j, c in enumerate(COLS):
    sv = per_seed[f"src_{c}" if j else "src_macro_f1"].to_numpy()
    pv = per_seed[f"ph_{c}" if j else "ph_macro_f1"].to_numpy()
    add(f"drop_{c}", sv - pv, R_drop, j, np.nan, np.nan, "EuroSAT val - PH test")
for r in ("CEB", "CLZ"):
    m = regions == r
    add(f"ph_macro_f1_{r}", per_seed[f"ph_macro_f1_{r}"], R_reg[r], 0, m.sum(), nb(ph_blocks[m]), f"PH test {r}")
summary = pd.DataFrame(summ)

d = per_seed["drop"].to_numpy()
t = stats.ttest_rel(per_seed["src_macro_f1"], per_seed["ph_macro_f1"])
w = stats.wilcoxon(d)
i = summary.index[summary["metric"] == "drop_macro_f1"][0]
summary.loc[i, ["paired_t", "paired_t_p", "wilcoxon_W", "wilcoxon_p"]] = [t.statistic, t.pvalue, w.statistic, w.pvalue]
summary.to_csv(TABLES / "e2_summary.csv", index=False)

# ---- figures ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
S = summary.set_index("metric")
names = ["macro-F1"] + PH_CLASSES

# 1. per-class F1, source vs PH
fig1 = pd.DataFrame({"class": names,
                     "src_mean": [S.loc[f"src_{c}", "mean"] for c in COLS],
                     "src_sd": [S.loc[f"src_{c}", "sd"] for c in COLS],
                     "src_ci_low": [S.loc[f"src_{c}", "block_ci_low"] for c in COLS],
                     "src_ci_high": [S.loc[f"src_{c}", "block_ci_high"] for c in COLS],
                     "ph_mean": [S.loc[f"ph_{c}", "mean"] for c in COLS],
                     "ph_sd": [S.loc[f"ph_{c}", "sd"] for c in COLS],
                     "ph_ci_low": [S.loc[f"ph_{c}", "block_ci_low"] for c in COLS],
                     "ph_ci_high": [S.loc[f"ph_{c}", "block_ci_high"] for c in COLS]})
fig1.to_csv(FIGS / "e2_per_class_f1.csv", index=False)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
y = np.arange(len(names))[::-1]
h = 0.36
for off, side, col, lab in ((h / 2, "src", BLUE, "EuroSAT val (source)"), (-h / 2, "ph", ORANGE, "PH test")):
    m = fig1[f"{side}_mean"]
    err = [m - fig1[f"{side}_ci_low"], fig1[f"{side}_ci_high"] - m]
    ax.barh(y + off, m, height=h - 0.04, color=col, label=lab, zorder=2)
    ax.errorbar(m, y + off, xerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    for k, c in enumerate(COLS):
        v = per_seed[f"{side}_{c}" if k else f"{side}_macro_f1"]
        ax.scatter(v, np.full(len(v), y[k] + off), s=6, color=INK, zorder=4)
ax.set_yticks(y, names)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.set_xlim(0, 1.02)
ax.set_xlabel("F1 (mean of 5 seeds; bars: 95% block-bootstrap CI; dots: seeds)")
ax.xaxis.grid(True, color=GRID, zorder=0)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
ax.set_title("E2: per-class F1, EuroSAT val vs PH test (7 classes, mapped)", fontsize=10, loc="left", pad=22)
fig.tight_layout()
fig.savefig(FIGS / "e2_per_class_f1.png", dpi=200)
plt.close(fig)

# 2. drop (source - PH)
fig2 = pd.DataFrame({"class": names,
                     "drop_mean": [S.loc[f"drop_{c}", "mean"] for c in COLS],
                     "drop_sd": [S.loc[f"drop_{c}", "sd"] for c in COLS],
                     "drop_ci_low": [S.loc[f"drop_{c}", "block_ci_low"] for c in COLS],
                     "drop_ci_high": [S.loc[f"drop_{c}", "block_ci_high"] for c in COLS]})
fig2.to_csv(FIGS / "e2_drop.csv", index=False)
fig, ax = plt.subplots(figsize=(6.0, 3.8))
m = fig2["drop_mean"]
ax.barh(y, m, height=0.6, color=ORANGE, zorder=2)
ax.errorbar(m, y, xerr=[m - fig2["drop_ci_low"], fig2["drop_ci_high"] - m], fmt="none",
            ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
for k, c in enumerate(COLS):
    v = (per_seed[f"src_{c}"] - per_seed[f"ph_{c}"]) if k else per_seed["drop"]
    ax.scatter(v, np.full(len(v), y[k]), s=6, color=INK, zorder=4)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(y, names)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.set_xlabel("F1 drop = EuroSAT val - PH test\n(mean of 5 seeds; bars: 95% block-bootstrap CI; dots: seeds)")
ax.xaxis.grid(True, color=GRID, zorder=0)
ax.set_title("E2: drop in F1 from EuroSAT to the Philippines", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(FIGS / "e2_drop.png", dpi=200)
plt.close(fig)

# 3. confusion matrix, 7 true x 10 predicted, raw (before mapping), summed over seeds
cm = np.zeros((len(PH_CLASSES), K), dtype=int)
for s in a.seeds:
    for ti, tc in enumerate(LABELS):
        cm[ti] += np.bincount(ph_pred[s][y_ph == tc], minlength=K)
pd.DataFrame(cm, index=pd.Index(PH_CLASSES, name="true"), columns=CLASSES).to_csv(FIGS / "e2_ph_confusion.csv")
fig, ax = plt.subplots(figsize=(7.6, 4.4))
rown = cm / cm.sum(1, keepdims=True)
ax.imshow(rown, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(cm.shape[0]):
    for j in range(K):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                color="white" if rown[i, j] > 0.55 else INK)
        if MAP[j] == LABELS[i]:   # counted correct after mapping
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=ORANGE, lw=1.6))
ax.set_xticks(range(K), CLASSES, rotation=40, ha="right")
ax.set_yticks(range(len(PH_CLASSES)), [f"{c} (n={int((y_ph == l).sum())})" for c, l in zip(PH_CLASSES, LABELS)])
ax.set_xlabel("predicted (10-way argmax, before mapping)")
ax.set_ylabel("true PH label")
ax.spines[:].set_visible(False)
ax.set_title(f"E2: PH test confusion, counts summed over {len(a.seeds)} seeds\n"
             "shade = row share; orange box = counted correct after mapping", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(FIGS / "e2_ph_confusion.png", dpi=200)
plt.close(fig)

# 4. grid of 16 CEB SeaLake test tiles, with the seeds' raw predictions
sl = test.index[(test["region"] == "CEB") & (test["label"] == "SeaLake")].to_numpy()
pick = np.sort(np.random.default_rng(0).choice(sl, size=min(16, len(sl)), replace=False))
grid_rows = []
fig, axs = plt.subplots(4, 4, figsize=(7.2, 8.0))
for axi, i in zip(axs.flat, pick):
    p = [CLASSES[ph_pred[s][i]] for s in a.seeds]
    top, n_top = pd.Series(p).value_counts().index[0], pd.Series(p).value_counts().iloc[0]
    grid_rows.append({"tile_file": test.loc[i, "tile_file"], "block": test.loc[i, "block"],
                      **{f"pred_seed{s}": q for s, q in zip(a.seeds, p)}, "majority": top,
                      "n_seeds_majority": n_top, "n_seeds_correct": sum(q == "SeaLake" for q in p)})
    axi.imshow(Image.open(Path(a.tiles) / test.loc[i, "path"]).convert("RGB"))
    axi.set_xticks([]); axi.set_yticks([])
    axi.set_title(f"{test.loc[i, 'tile_file'][19:-4]}\n{top} {n_top}/{len(a.seeds)}", fontsize=7)
for axi in axs.flat[len(pick):]:
    axi.axis("off")
fig.suptitle(f"E2: 16 of {len(sl)} CEB SeaLake test tiles (random, seed 0); "
             "caption: majority raw prediction over seeds", fontsize=9)
fig.tight_layout()
fig.savefig(FIGS / "e2_ceb_sealake_grid.png", dpi=200)
plt.close(fig)
pd.DataFrame(grid_rows).to_csv(FIGS / "e2_ceb_sealake_grid.csv", index=False)

# ---- printout ----------------------------------------------------------------------------
print("\nPH test tiles per class (split_r1 == test):")
print(test.groupby(["label", "region"]).size().unstack(fill_value=0).assign(total=lambda t: t.sum(axis=1)).to_string())
print(f"total {len(test)} tiles in {nb(ph_blocks)} blocks")
show = summary[["metric", "mean", "sd", "block_ci_low", "block_ci_high", "block_boot_n_valid"]]
print("\n" + show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"\npaired t = {t.statistic:.2f}, p = {t.pvalue:.2g}; Wilcoxon W = {w.statistic:.0f}, p = {w.pvalue:.3g}")
print(f"source macro-F1 without Highway-true val tiles (sensitivity): "
      f"{per_seed['src_macro_f1_no_highway_true'].mean():.3f} ± {per_seed['src_macro_f1_no_highway_true'].std(ddof=1):.3f}")
print(f"share of PH test predictions that are Highway: {per_seed['ph_highway_pred_share'].mean():.3f}")
