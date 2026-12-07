"""E5 on the Philippine tiles: does matching the target's pixel statistics to EuroSAT help?

Same models, same 508 PH test tiles and same scoring as E2 (src/e2_ph_eval.py): 10-way argmax,
Pasture -> HerbaceousVegetation, PermanentCrop -> AnnualCrop, Highway stays wrong, primary
metric = macro-F1 over the 7 PH classes. Only the INPUT pixels change. The PH tiles are RGB
PNGs already stretched 0-3000 -> 0-255 (ph data card), so the methods work on 0-255 values:

  none     the PNG as it is (this is E2; the reference).
  meanstd  per-channel: subtract the PH mean, divide by the PH sd, then rescale to the EuroSAT
           train mean and sd (each domain standardised with its own statistics).
  hist     per-channel histogram matching of the PH pixels to the EuroSAT train pixels.

The PH statistics are estimated from unlabelled tiles of the PH ADAPT split only (--fit-on adapt,
default), so no test tile is used to fit anything and no label is used at all. The EuroSAT
reference is the train split (RGB, same fixed stretch) read from the cache that train_e4_e5.py
wrote. The models are the ones trained on EuroSAT with fixed stretch (default: the E4/E5 RGB
reference runs, models/e45_rgb_stretch_seed<N>.keras); use --model-prefix e1_smallcnn_rgb for M1's.

Usage (from the repo root):  python src/e5_ph_match.py
Writes results/preds/e5_ph_<method>_seed<N>.npz, results/tables/e5_ph_per_seed.csv,
e5_ph_summary.csv, e5_ph_vs_none.csv (paired, block bootstrap) and e5_ph_channel_means.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data_ms import apply_hist_lut, apply_meanstd, fit_hist_lut, fit_meanstd
from evaluate import bootstrap_ci_blocks, f1_vector

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="ph_tiles/ph_split.csv")
ap.add_argument("--tiles", default="ph_tiles")
ap.add_argument("--models", default="models")
ap.add_argument("--model-prefix", default="e45_rgb_stretch")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--methods", nargs="+", default=["none", "meanstd", "hist"],
                choices=["none", "meanstd", "hist"])
ap.add_argument("--fit-on", default="adapt", choices=["adapt", "all"],
                help="PH tiles whose (unlabelled) pixels set the statistics; 'all' includes test tiles")
ap.add_argument("--splits-csv", default="data_card/splits.csv")
ap.add_argument("--ref-cache", default="data/_cache_ms/ms_rgb_train.npz")
ap.add_argument("--n-boot", type=int, default=2000)
a = ap.parse_args()

PREDS, TABLES = Path("results/preds"), Path("results/tables")
for p in (PREDS, TABLES):
    p.mkdir(parents=True, exist_ok=True)

# ---- classes, mapping (identical to E2) ----------------------------------------------------
sp = pd.read_csv(a.splits_csv)
CLASSES = sorted(sp["label"].unique())
PH_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Industrial",
              "Residential", "River", "SeaLake"]
LABELS = [CLASSES.index(c) for c in PH_CLASSES]
MAP = np.arange(len(CLASSES))
MAP[CLASSES.index("Pasture")] = CLASSES.index("HerbaceousVegetation")
MAP[CLASSES.index("PermanentCrop")] = CLASSES.index("AnnualCrop")
K = len(CLASSES)
f1v = lambda yt, yp: f1_vector(yt, yp, K, labels=LABELS)        # [macro, 7 per-class]
COLS = ["macro_f1"] + [f"f1_{c}" for c in PH_CLASSES]

# ---- PH tiles ------------------------------------------------------------------------------
ph = pd.read_csv(a.split)
test = ph[ph["split_r1"] == "test"].sort_values("tile_file").reset_index(drop=True)   # as in E2
fit = ph if a.fit_on == "all" else ph[ph["split_r1"] == "adapt"]


def read_imgs(paths):
    return np.stack([np.asarray(Image.open(Path(a.tiles) / p).convert("RGB"), dtype=np.uint8)
                     for p in paths])


x_test, x_fit = read_imgs(test["path"]), read_imgs(fit["path"])
y_ph = np.array([CLASSES.index(l) for l in test["label"]], dtype=np.int64)
blocks = test["block"].to_numpy()
print(f"PH test {len(test)} tiles in {len(np.unique(blocks))} blocks | statistics fitted on "
      f"{len(fit)} PH tiles ({a.fit_on})")

# ---- EuroSAT train reference (same fixed stretch as the PNGs) --------------------------------
with np.load(a.ref_cache) as z:
    raw = z["x"]
ref_labels = sp[sp["split"] == "train"]["label"].to_numpy()
assert len(raw) == len(ref_labels), "cache does not match splits.csv; rebuild it with train_e4_e5.py"
ref = (np.clip(raw[..., :3].astype("float32") / 3000.0, 0, 1) * 255).astype("uint8")   # R, G, B


# ---- the three input methods (functions in data_ms.py) ----------------------------------------
lut = fit_hist_lut(x_fit, ref)
ms = fit_meanstd(x_fit, ref)


def transform(x, method):
    if method == "none":
        return x.astype("float32")
    return apply_hist_lut(x, lut) if method == "hist" else apply_meanstd(x, ms)


# ---- diagnostic: mean pixel value per class, PH vs EuroSAT -------------------------------------
rows = []
for c in PH_CLASSES:
    for dom, arr in (("PH", x_test[test["label"].to_numpy() == c]),
                     ("EuroSAT train", ref[ref_labels == c])):
        m = arr.reshape(-1, 3).mean(0)
        rows.append({"class": c, "domain": dom, "n_tiles": len(arr),
                     "mean_R": m[0], "mean_G": m[1], "mean_B": m[2]})
pd.DataFrame(rows).to_csv(TABLES / "e5_ph_channel_means.csv", index=False)
print("\nmean pixel value (0-255) per class:")
print(pd.DataFrame(rows).round(1).to_string(index=False))

# ---- predict ----------------------------------------------------------------------------------
import keras

pred = {m: {} for m in a.methods}
xs = {m: transform(x_test, m) for m in a.methods}
for s in a.seeds:
    model = keras.models.load_model(Path(a.models) / f"{a.model_prefix}_seed{s}.keras")
    for m in a.methods:
        probs = model.predict(xs[m], batch_size=256, verbose=0)
        assert probs.shape[1] == K
        pred[m][s] = probs.argmax(1)
        np.savez(PREDS / f"e5_ph_{m}_seed{s}.npz", y_true=y_ph, y_pred=pred[m][s],
                 y_pred_mapped=MAP[pred[m][s]], probs=probs, classes=np.array(CLASSES),
                 tile_file=test["tile_file"].to_numpy(str), block=blocks.astype(str))
    print(f"seed {s}: predicted with {a.methods}")

# ---- per seed and summary ----------------------------------------------------------------------
per_seed = []
for m in a.methods:
    for s in a.seeds:
        v = f1v(y_ph, MAP[pred[m][s]])
        per_seed.append({"method": m, "seed": s, **dict(zip(COLS, v))})
per_seed = pd.DataFrame(per_seed)
per_seed.to_csv(TABLES / "e5_ph_per_seed.csv", index=False)

stack = {m: np.stack([MAP[pred[m][s]] for s in a.seeds], 1) for m in a.methods}   # tiles x seeds
summ = []
for m in a.methods:
    b = bootstrap_ci_blocks(y_ph, stack[m], blocks, f1v, n_boot=a.n_boot, seed=0)
    ps = per_seed[per_seed["method"] == m]
    for j, c in enumerate(COLS):
        summ.append({"method": m, "metric": c, "mean": ps[c].mean(), "sd": ps[c].std(ddof=1),
                     "n_seeds": len(ps), "block_ci_low": b["ci_low"][j], "block_ci_high": b["ci_high"][j]})
summary = pd.DataFrame(summ)
summary.to_csv(TABLES / "e5_ph_summary.csv", index=False)

# ---- paired comparison with "none": same blocks resampled for both sides -----------------------
cmp_rows = []
if "none" in a.methods:
    for m in [x for x in a.methods if x != "none"]:
        na = stack[m].shape[1]
        joint = np.concatenate([stack[m], stack["none"]], axis=1)
        metric = lambda yt, yp: f1v(yt, yp[:, :na]) - f1v(yt, yp[:, na:])
        r = bootstrap_ci_blocks(y_ph, joint, blocks, metric, n_boot=a.n_boot, seed=1)
        spread = max(per_seed[per_seed["method"] == m]["macro_f1"].std(ddof=1),
                     per_seed[per_seed["method"] == "none"]["macro_f1"].std(ddof=1))
        for j, c in enumerate(COLS):
            excl = bool(r["ci_low"][j] > 0 or r["ci_high"][j] < 0)
            cmp_rows.append({"method": m, "metric": c, "diff_vs_none": r["point"][j],
                             "ci_low": r["ci_low"][j], "ci_high": r["ci_high"][j],
                             "excludes_zero": excl, "larger_seed_sd_macro": spread,
                             "supported": excl and abs(r["point"][j]) > spread if j == 0 else np.nan})
cmp = pd.DataFrame(cmp_rows)
cmp.to_csv(TABLES / "e5_ph_vs_none.csv", index=False)

print("\nPH test macro-F1 (7 classes), mean +/- sd over seeds:")
for m in a.methods:
    r = summary[(summary["method"] == m) & (summary["metric"] == "macro_f1")].iloc[0]
    print(f"  {m:8s} {r['mean']:.3f} +/- {r['sd']:.3f}   95% block CI of the seed-mean "
          f"[{r['block_ci_low']:.3f}, {r['block_ci_high']:.3f}]")
if len(cmp):
    print("\nPaired difference vs none (macro-F1):")
    for _, r in cmp[cmp["metric"] == "macro_f1"].iterrows():
        print(f"  {r['method']:8s} {r['diff_vs_none']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
              f"  larger seed sd {r['larger_seed_sd_macro']:.3f}  ->  "
              f"{'supported' if r['supported'] else 'not shown to be real'}")
    print("\nPer-class differences (exploratory):")
    print(cmp[cmp["metric"] != "macro_f1"].round(3).to_string(index=False))
