"""E4 (band ablation) and E5 (raw standardisation) on the 508 Philippine test tiles.

Scores the already-trained 5-seed EuroSAT models (models/e45_*_seed<N>.keras) on the six-band
Philippine tiles in ph_tiles_ms/ph_ms_tiles.npz using the exact E2 evaluation protocol:
  - Test set: split_r1 == "test" (508 tiles, 249 blocks), sorted by tile_file.
  - 10-way argmax, then Pasture -> HerbaceousVegetation, PermanentCrop -> AnnualCrop,
    Highway stays Highway (counted as wrong).
  - Primary metric: macro-F1 over the 7 PH classes.

Arms scored:
  rgb_stretch          B04, B03, B02 with fixed stretch 0-3000 -> 0-255 (reference; matches e5_ph_none)
  rgbnir_stretch       + B08 (NIR), fixed stretch (E4, tests H3)
  rgbnirswir_stretch   + B08, B11, B12 (NIR + SWIR), fixed stretch (E4, tests H3)
  rgb_standardise_src  raw unclipped B04, B03, B02 standardised with EuroSAT train stats (E5)
  rgb_standardise_ph   raw unclipped B04, B03, B02 standardised with unlabelled PH adapt stats (E5)

Also records EuroSAT train vs PH test raw reflectance means across all 6 bands as a diagnostic.

Usage (from the repo root):  python src/e45_ph_eval.py
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from data_ms import BAND_SETS, fit_standardiser, fixed_stretch, standardise
from evaluate import bootstrap_ci_blocks, f1_vector

warnings.filterwarnings("ignore", "Mean of empty slice")

PH_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Industrial",
    "Residential", "River", "SeaLake",
]
EXPECTED_BANDS = ["B04", "B03", "B02", "B08", "B11", "B12"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms-npz", default="ph_tiles_ms/ph_ms_tiles.npz")
    ap.add_argument("--ms-csv", default="ph_tiles_ms/ph_ms_tiles.csv")
    ap.add_argument("--ph-split", default="ph_tiles/ph_split.csv")
    ap.add_argument("--splits-csv", default="data_card/splits.csv")
    ap.add_argument("--models", default="models")
    ap.add_argument("--norm-stats", default="results/tables/e45_rgb_standardise_norm_stats.json")
    ap.add_argument("--eurosat-cache", default="data/_cache_ms/ms_rgbnirswir_train.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--repredict", action="store_true",
                    help="ignore saved e45_ph_* prediction files and re-run Keras inference")
    a = ap.parse_args()

    PREDS, TABLES = Path("results/preds"), Path("results/tables")
    for p in (PREDS, TABLES):
        p.mkdir(parents=True, exist_ok=True)

    # ---- classes and mapping (identical to E2 and E5) --------------------------------------
    sp = pd.read_csv(a.splits_csv)
    CLASSES = sorted(sp["label"].unique())
    LABELS = [CLASSES.index(c) for c in PH_CLASSES]
    MAP = np.arange(len(CLASSES))
    MAP[CLASSES.index("Pasture")] = CLASSES.index("HerbaceousVegetation")
    MAP[CLASSES.index("PermanentCrop")] = CLASSES.index("AnnualCrop")
    K = len(CLASSES)
    f1v = lambda yt, yp: f1_vector(yt, yp, K, labels=LABELS)
    COLS = ["macro_f1"] + [f"f1_{c}" for c in PH_CLASSES]

    # ---- load PH multispectral tiles and verify alignment with ph_split.csv ----------------
    with np.load(a.ms_npz) as z:
        x_all = z["x"]
        bands = [str(b) for b in z["bands"]]
        npz_files = [str(f) for f in z["tile_file"]]
    assert bands == EXPECTED_BANDS, f"unexpected band order: {bands}"

    ms_df = pd.read_csv(a.ms_csv)
    assert list(ms_df["tile_file"]) == npz_files, "ph_ms_tiles.csv order does not match npz"

    ph_ref = pd.read_csv(a.ph_split)
    ref_test = ph_ref[ph_ref["split_r1"] == "test"].sort_values("tile_file").reset_index(drop=True)

    test_mask = (ms_df["split_r1"] == "test").to_numpy()
    adapt_mask = (ms_df["split_r1"] == "adapt").to_numpy()
    test_df = ms_df[test_mask].reset_index(drop=True)
    x_test_raw = x_all[test_mask]
    x_adapt_raw = x_all[adapt_mask]

    # Ensure sorted by tile_file identically to E2 / e5_ph_match
    order = np.argsort(test_df["tile_file"].to_numpy(str))
    test_df = test_df.iloc[order].reset_index(drop=True)
    x_test_raw = x_test_raw[order]
    assert list(test_df["tile_file"]) == list(ref_test["tile_file"]), "test tile order differs from ph_split.csv"
    assert list(test_df["label"]) == list(ref_test["label"]), "test labels differ from ph_split.csv"
    assert list(test_df["block"]) == list(ref_test["block"]), "test blocks differ from ph_split.csv"

    y_ph = np.array([CLASSES.index(l) for l in test_df["label"]], dtype=np.int64)
    blocks = test_df["block"].to_numpy()
    regions = test_df["region"].to_numpy()
    print(f"PH MS test: {len(test_df)} tiles in {len(np.unique(blocks))} blocks | "
          f"adapt: {len(x_adapt_raw)} tiles | bands: {bands}")

    # ---- diagnostic: raw 6-band reflectance means, PH test vs EuroSAT train ----------------
    euro_stats_path = Path(a.eurosat_cache)
    if euro_stats_path.exists():
        with np.load(euro_stats_path) as z:
            eu_raw = z["x"]
        eu_labels = sp[sp["split"] == "train"]["label"].to_numpy()
        assert len(eu_raw) == len(eu_labels)
        b_rows = []
        for c in PH_CLASSES:
            for dom, arr in (("PH test", x_test_raw[test_df["label"].to_numpy() == c]),
                             ("EuroSAT train", eu_raw[eu_labels == c])):
                m = arr.reshape(-1, 6).mean(0)
                b_rows.append({"class": c, "domain": dom, "n_tiles": len(arr),
                               **{f"mean_{b}": float(v) for b, v in zip(EXPECTED_BANDS, m)}})
        for dom, arr in (("PH test (all 7)", x_test_raw),
                         ("PH adapt (unlabelled)", x_adapt_raw),
                         ("EuroSAT train (all 10)", eu_raw)):
            m = arr.reshape(-1, 6).mean(0)
            b_rows.append({"class": "ALL", "domain": dom, "n_tiles": len(arr),
                           **{f"mean_{b}": float(v) for b, v in zip(EXPECTED_BANDS, m)}})
        pd.DataFrame(b_rows).to_csv(TABLES / "e45_ph_band_means.csv", index=False)
        print("wrote results/tables/e45_ph_band_means.csv")

    # ---- prepare inputs for each arm -------------------------------------------------------
    eu_norm_stats = json.loads(Path(a.norm_stats).read_text())
    ph_adapt_stats = fit_standardiser(x_adapt_raw[..., :3])
    print("EuroSAT RGB train stats:", {k: [round(v, 1) for v in vs] for k, vs in eu_norm_stats.items()})
    print("PH adapt RGB raw stats: ", {k: [round(v, 1) for v in vs] for k, vs in ph_adapt_stats.items()})

    arms = [
        ("rgb_stretch",         "e45_rgb_stretch",        fixed_stretch(x_test_raw[..., :3])),
        ("rgbnir_stretch",      "e45_rgbnir_stretch",     fixed_stretch(x_test_raw[..., :4])),
        ("rgbnirswir_stretch",  "e45_rgbnirswir_stretch", fixed_stretch(x_test_raw[..., :6])),
        ("rgb_standardise_src", "e45_rgb_standardise",    standardise(x_test_raw[..., :3], eu_norm_stats)),
        ("rgb_standardise_ph",  "e45_rgb_standardise",    standardise(x_test_raw[..., :3], ph_adapt_stats)),
    ]

    # ---- predict with saved models (no retraining; reuse saved npz unless --repredict) -----
    keras = None
    pred = {arm: {} for arm, _, _ in arms}
    for arm, prefix, x_in in arms:
        for s in a.seeds:
            out_npz = PREDS / f"e45_ph_{arm}_seed{s}.npz"
            if out_npz.exists() and not a.repredict:
                z = np.load(out_npz)
                assert list(z["tile_file"]) == list(test_df["tile_file"]), f"{out_npz}: tile order differs"
                pred[arm][s] = z["y_pred"]
                continue
            if keras is None:
                import keras
            model = keras.models.load_model(Path(a.models) / f"{prefix}_seed{s}.keras")
            probs = model.predict(x_in, batch_size=256, verbose=0)
            assert probs.shape == (len(test_df), K)
            pred[arm][s] = probs.argmax(1)
            np.savez(
                out_npz,
                y_true=y_ph, y_pred=pred[arm][s], y_pred_mapped=MAP[pred[arm][s]],
                probs=probs, classes=np.array(CLASSES), ph_classes=np.array(PH_CLASSES),
                tile_file=test_df["tile_file"].to_numpy(str),
                region=regions.astype(str), block=blocks.astype(str),
            )
        print(f"arm {arm:20s}: loaded/predicted {len(a.seeds)} seeds")

    # Sanity check: rgb_stretch must match existing e5_ph_none predictions identically
    e5_none_ok = True
    for s in a.seeds:
        p_e5 = PREDS / f"e5_ph_none_seed{s}.npz"
        if p_e5.exists():
            z = np.load(p_e5)
            if not np.array_equal(pred["rgb_stretch"][s], z["y_pred"]):
                e5_none_ok = False
                diff = int(np.sum(pred["rgb_stretch"][s] != z["y_pred"]))
                print(f"WARNING: rgb_stretch seed {s} differs from e5_ph_none on {diff} tiles")
    if e5_none_ok:
        print("Sanity check PASSED: rgb_stretch predictions match e5_ph_none identically on all seeds.")

    # ---- per-seed table (overall + CEB / CLZ + 7-class mapped EuroSAT val) -----------------
    per_seed_rows = []
    for arm, prefix, _ in arms:
        for s in a.seeds:
            pm = MAP[pred[arm][s]]
            v = f1v(y_ph, pm)
            row = {"arm": arm, "model_prefix": prefix, "seed": s, **dict(zip(COLS, v))}
            for r in ("CEB", "CLZ"):
                m = regions == r
                row[f"macro_f1_{r}"] = float(f1v(y_ph[m], pm[m])[0])
            row["highway_pred_share"] = float(np.mean(pred[arm][s] == CLASSES.index("Highway")))
            # Also compute 7-class mapped EuroSAT val macro-F1 for domain drop
            src_p = PREDS / f"{prefix}_seed{s}_val.npz"
            if src_p.exists():
                sz = np.load(src_p)
                sv = f1v(MAP[sz["y_true"].astype(np.int64)], MAP[sz["y_pred"].astype(np.int64)])
                row["eurosat_7class_macro_f1"] = float(sv[0])
                row["drop_7class"] = float(sv[0] - v[0])
            per_seed_rows.append(row)
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(TABLES / "e45_ph_per_seed.csv", index=False)

    # ---- summary table with 95% block-bootstrap CI of seed-mean ----------------------------
    stack = {arm: np.stack([MAP[pred[arm][s]] for s in a.seeds], 1) for arm, _, _ in arms}
    summ_rows = []
    for arm, prefix, _ in arms:
        b = bootstrap_ci_blocks(y_ph, stack[arm], blocks, f1v, n_boot=a.n_boot, seed=0)
        ps = per_seed[per_seed["arm"] == arm]
        for j, c in enumerate(COLS):
            summ_rows.append({
                "arm": arm, "model_prefix": prefix, "metric": c,
                "mean": float(ps[c].mean()), "sd": float(ps[c].std(ddof=1)),
                "n_seeds": len(ps),
                "block_ci_low": float(b["ci_low"][j]), "block_ci_high": float(b["ci_high"][j]),
            })
        for r in ("CEB", "CLZ"):
            m = regions == r
            br = bootstrap_ci_blocks(y_ph[m], stack[arm][m], blocks[m],
                                     lambda yt, yp: f1v(yt, yp)[0], n_boot=a.n_boot, seed=0)
            col = f"macro_f1_{r}"
            summ_rows.append({
                "arm": arm, "model_prefix": prefix, "metric": col,
                "mean": float(ps[col].mean()), "sd": float(ps[col].std(ddof=1)),
                "n_seeds": len(ps),
                "block_ci_low": float(br["ci_low"]), "block_ci_high": float(br["ci_high"]),
            })
    summary = pd.DataFrame(summ_rows)
    summary.to_csv(TABLES / "e45_ph_summary.csv", index=False)

    # ---- paired block-bootstrap comparisons (same blocks resampled for A and B) ------------
    pairs = [
        ("rgbnir_stretch",      "rgb_stretch",         "E4 PH: RGB+NIR vs RGB (stretch)"),
        ("rgbnirswir_stretch",  "rgb_stretch",         "E4 PH: RGB+NIR+SWIR vs RGB (stretch)"),
        ("rgbnirswir_stretch",  "rgbnir_stretch",      "E4 PH: RGB+NIR+SWIR vs RGB+NIR (stretch)"),
        ("rgb_standardise_src", "rgb_stretch",         "E5 PH: standardise (EuroSAT stats) vs stretch"),
        ("rgb_standardise_ph",  "rgb_stretch",         "E5 PH: standardise (PH adapt stats) vs stretch"),
        ("rgb_standardise_ph",  "rgb_standardise_src", "E5 PH: standardise (PH adapt vs EuroSAT stats)"),
    ]
    cmp_rows = []
    for arm_a, arm_b, label in pairs:
        na = stack[arm_a].shape[1]
        joint = np.concatenate([stack[arm_a], stack[arm_b]], axis=1)
        metric = lambda yt, yp: f1v(yt, yp[:, :na]) - f1v(yt, yp[:, na:])
        r = bootstrap_ci_blocks(y_ph, joint, blocks, metric, n_boot=a.n_boot, seed=1)
        sd_a = float(per_seed[per_seed["arm"] == arm_a]["macro_f1"].std(ddof=1))
        sd_b = float(per_seed[per_seed["arm"] == arm_b]["macro_f1"].std(ddof=1))
        spread = max(sd_a, sd_b)
        for j, c in enumerate(COLS):
            excl = bool(r["ci_low"][j] > 0 or r["ci_high"][j] < 0)
            cmp_rows.append({
                "comparison": label, "arm_a": arm_a, "arm_b": arm_b, "metric": c,
                "diff_a_minus_b": float(r["point"][j]),
                "ci_low": float(r["ci_low"][j]), "ci_high": float(r["ci_high"][j]),
                "excludes_zero": excl, "larger_seed_sd_macro": spread,
                "supported": bool(excl and abs(r["point"][j]) > spread) if j == 0 else np.nan,
            })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(TABLES / "e45_ph_comparisons.csv", index=False)

    # ---- printout --------------------------------------------------------------------------
    print("\nPH test macro-F1 (7 classes, 508 tiles, 249 blocks), mean +/- sd over 5 seeds:")
    for arm, _, _ in arms:
        r = summary[(summary["arm"] == arm) & (summary["metric"] == "macro_f1")].iloc[0]
        ps = per_seed[per_seed["arm"] == arm]
        print(f"  {arm:20s} {r['mean']:.3f} +/- {r['sd']:.3f}  "
              f"95% block CI [{r['block_ci_low']:.3f}, {r['block_ci_high']:.3f}]  "
              f"(EuroSAT 7-cls {ps['eurosat_7class_macro_f1'].mean():.3f}, drop {ps['drop_7class'].mean():.3f})")

    print("\nPaired comparisons on PH test (macro-F1):")
    for _, r in cmp_df[cmp_df["metric"] == "macro_f1"].iterrows():
        verdict = "SUPPORTED" if r["supported"] else "not shown"
        print(f"  {r['comparison']:48s} {r['diff_a_minus_b']:+.3f} "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  max_sd={r['larger_seed_sd_macro']:.3f} -> {verdict}")


if __name__ == "__main__":
    main()
