"""E3 tables with the agreed scoring, paired seed by seed against E2 (the E1 small CNN).

Reads (written by train_e3_transfer.py --ph-dir ph_tiles, and by e2_ph_eval.py):
  results/preds/e3_<bb>_<stage>_ph_seed<N>.npz    Philippine test predictions (508 tiles)
  results/preds/e3_<bb>_<stage>_seed<N>_val.npz    EuroSAT val predictions
  results/preds/e2_ph_seed<N>.npz                  E2 Philippine predictions (same tile order)

Scoring is the same as E2: 10-way argmax, Pasture -> HerbaceousVegetation and
PermanentCrop -> AnnualCrop, a Highway prediction stays Highway and counts as wrong,
macro-F1 over the 7 PH classes (f1_vector with an explicit class list). The EuroSAT side
keeps Highway-true tiles and uses the same mapping.

Usage (from the repo root):  python src/e3_eval.py
Writes, per backbone and stage:
  results/tables/e3_<bb>_<stage>_per_seed.csv and e3_<bb>_<stage>_summary.csv
and results/tables/e3_main_table.csv (one row per model, with the E2 baseline).
Uncertainty: mean +- SD over seeds; 95% CI = block bootstrap of the seed-mean (whole spatial
blocks resampled, 2000 replicates). The E3 - E2 difference is paired seed by seed (paired t-test
and Wilcoxon) and its CI resamples the same blocks for both models.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from evaluate import f1_vector

warnings.filterwarnings("ignore", "Mean of empty slice")

ap = argparse.ArgumentParser()
ap.add_argument("--backbones", nargs="+", default=["mobilenetv2", "resnet50v2"])
ap.add_argument("--stages", nargs="+", default=["frozen", "finetune"])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--n-boot", type=int, default=2000)
a = ap.parse_args()

PREDS, TABLES = Path("results/preds"), Path("results/tables")
TABLES.mkdir(parents=True, exist_ok=True)
PH_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Industrial",
              "Residential", "River", "SeaLake"]
COLS = ["macro_f1"] + [f"f1_{c}" for c in PH_CLASSES]

e2 = {s: np.load(PREDS / f"e2_ph_seed{s}.npz") for s in a.seeds}
first = e2[a.seeds[0]]
CLASSES = [str(c) for c in first["classes"]]
K = len(CLASSES)
LABELS = [CLASSES.index(c) for c in PH_CLASSES]
MAP = np.arange(K)
MAP[CLASSES.index("Pasture")] = CLASSES.index("HerbaceousVegetation")
MAP[CLASSES.index("PermanentCrop")] = CLASSES.index("AnnualCrop")
f1v = lambda yt, yp: f1_vector(yt, yp, K, labels=LABELS)           # [macro, 7 per-class]

tile_file, y_ph = list(first["tile_file"]), first["y_true"].astype(np.int64)
ph_blocks, regions = first["block"], first["region"].astype(str)
e2_pm = {s: MAP[e2[s]["y_pred"]] for s in a.seeds}
e2_stack = np.stack([e2_pm[s] for s in a.seeds], 1)


def members_of(blocks):
    _, inv = np.unique(blocks, return_inverse=True)
    return [np.flatnonzero(inv == b) for b in range(inv.max() + 1)]


def reps(y, stacks, blocks, seed):
    """n_boot x len(stacks) x 8 replicates; every stack is scored on the same resampled blocks."""
    mem, rng, out = members_of(blocks), np.random.default_rng(seed), []
    for _ in range(a.n_boot):
        idx = np.concatenate([mem[b] for b in rng.choice(len(mem), len(mem), replace=True)])
        out.append([f1v(y[idx], s[idx]) for s in stacks])
    return np.asarray(out)


ci = lambda R: np.nanpercentile(R, [2.5, 97.5], axis=0)
main_rows = []
e2s = pd.read_csv(TABLES / "e2_summary.csv").set_index("metric") if (TABLES / "e2_summary.csv").exists() else None

for bb in a.backbones:
    for stage in a.stages:
        ph_files = {s: PREDS / f"e3_{bb}_{stage}_ph_seed{s}.npz" for s in a.seeds}
        val_files = {s: PREDS / f"e3_{bb}_{stage}_seed{s}_val.npz" for s in a.seeds}
        missing = [f for f in list(ph_files.values()) + list(val_files.values()) if not f.exists()]
        if missing:
            print(f"skip {bb} {stage}: missing {len(missing)} files, e.g. {missing[0]}")
            continue
        ph = {s: np.load(f) for s, f in ph_files.items()}
        val = {s: np.load(f) for s, f in val_files.items()}
        for s in a.seeds:
            assert list(ph[s]["tile_file"]) == tile_file, f"{ph_files[s]}: tile order differs from E2"
            assert np.array_equal(MAP[ph[s]["y_pred"]], ph[s]["y_pred_mapped"]), "mapping differs"
        y_src_raw, src_blocks = val[a.seeds[0]]["y_true"].astype(np.int64), val[a.seeds[0]]["block"]
        y_src = MAP[y_src_raw]
        src_pred = {s: MAP[val[s]["y_pred"].astype(np.int64)] for s in a.seeds}
        ph_pred = {s: ph[s]["y_pred_mapped"] for s in a.seeds}

        rows = []
        for s in a.seeds:
            p, sr, e = f1v(y_ph, ph_pred[s]), f1v(y_src, src_pred[s]), f1v(y_ph, e2_pm[s])
            row = {"seed": s, "ph_macro_f1": p[0], "src_macro_f1": sr[0], "drop": sr[0] - p[0],
                   "e2_ph_macro_f1": e[0], "diff_vs_e2": p[0] - e[0]}
            row.update({f"ph_{c}": v for c, v in zip(COLS[1:], p[1:])})
            row.update({f"src_{c}": v for c, v in zip(COLS[1:], sr[1:])})
            for r in ("CEB", "CLZ"):
                m = regions == r
                row[f"ph_macro_f1_{r}"] = f1v(y_ph[m], ph_pred[s][m])[0]
            row["ph_highway_pred_share"] = float(np.mean(ph[s]["y_pred"] == CLASSES.index("Highway")))
            rows.append(row)
        per_seed = pd.DataFrame(rows)
        per_seed.to_csv(TABLES / f"e3_{bb}_{stage}_per_seed.csv", index=False)

        ph_stack = np.stack([ph_pred[s] for s in a.seeds], 1)
        src_stack = np.stack([src_pred[s] for s in a.seeds], 1)
        R_ph = reps(y_ph, [ph_stack, e2_stack], ph_blocks, seed=0)      # E3 and E2 on the same blocks
        R_src = reps(y_src, [src_stack], src_blocks, seed=1)[:, 0]
        R_e3, R_e2 = R_ph[:, 0], R_ph[:, 1]
        R_drop = R_src - R_e3                                            # independent resampling, as E2
        R_diff = R_e3 - R_e2
        R_reg = {r: reps(y_ph[regions == r], [ph_stack[regions == r]], ph_blocks[regions == r], seed=2 + i)[:, 0]
                 for i, r in enumerate(("CEB", "CLZ"))}

        summ = []

        def add(metric, vals, R, j, side, n_tiles=np.nan):
            lo, hi = ci(R)
            summ.append({"metric": metric, "side": side, "mean": np.mean(vals),
                         "sd": np.std(vals, ddof=1), "n_seeds": len(vals), "block_ci_low": lo[j],
                         "block_ci_high": hi[j], "block_boot_n_valid": int(np.sum(~np.isnan(R[:, j]))),
                         "n_tiles": n_tiles})

        col = lambda side, j, c: per_seed[f"{side}_{c}" if j else f"{side}_macro_f1"]
        for j, c in enumerate(COLS):
            add(f"ph_{c}", col("ph", j, c), R_e3, j, "PH test", len(y_ph))
        for j, c in enumerate(COLS):
            add(f"src_{c}", col("src", j, c), R_src, j, "EuroSAT val", len(y_src))
        for j, c in enumerate(COLS):
            add(f"drop_{c}", col("src", j, c) - col("ph", j, c), R_drop, j, "EuroSAT val - PH test")
        for j, c in enumerate(COLS):
            e2c = np.array([f1v(y_ph, e2_pm[s])[j] for s in a.seeds])
            add(f"diff_vs_e2_{c}", col("ph", j, c).to_numpy() - e2c, R_diff, j, "E3 - E2 on PH test")
        for r in ("CEB", "CLZ"):
            add(f"ph_macro_f1_{r}", per_seed[f"ph_macro_f1_{r}"], R_reg[r], 0, f"PH test {r}", int((regions == r).sum()))
        summary = pd.DataFrame(summ)

        d3 = per_seed["drop"].to_numpy()
        t_drop, w_drop = stats.ttest_rel(per_seed["src_macro_f1"], per_seed["ph_macro_f1"]), stats.wilcoxon(d3)
        dd = per_seed["diff_vs_e2"].to_numpy()
        t_e2 = stats.ttest_rel(per_seed["ph_macro_f1"], per_seed["e2_ph_macro_f1"])
        w_e2 = stats.wilcoxon(dd) if np.any(dd != 0) else None
        i = summary.index[summary["metric"] == "drop_macro_f1"][0]
        summary.loc[i, ["paired_t", "paired_t_p", "wilcoxon_W", "wilcoxon_p"]] = [
            t_drop.statistic, t_drop.pvalue, w_drop.statistic, w_drop.pvalue]
        i = summary.index[summary["metric"] == "diff_vs_e2_macro_f1"][0]
        summary.loc[i, ["paired_t", "paired_t_p", "wilcoxon_W", "wilcoxon_p"]] = [
            t_e2.statistic, t_e2.pvalue, w_e2.statistic if w_e2 else np.nan, w_e2.pvalue if w_e2 else np.nan]
        summary.to_csv(TABLES / f"e3_{bb}_{stage}_summary.csv", index=False)

        S = summary.set_index("metric")
        main_rows.append({
            "model": f"{bb} ({stage})", "n_seeds": len(a.seeds),
            "ph_macro_f1": S.loc["ph_macro_f1", "mean"], "ph_sd": S.loc["ph_macro_f1", "sd"],
            "ph_ci_low": S.loc["ph_macro_f1", "block_ci_low"], "ph_ci_high": S.loc["ph_macro_f1", "block_ci_high"],
            "src_macro_f1": S.loc["src_macro_f1", "mean"], "src_sd": S.loc["src_macro_f1", "sd"],
            "drop": S.loc["drop_macro_f1", "mean"],
            "diff_vs_e2": S.loc["diff_vs_e2_macro_f1", "mean"],
            "diff_ci_low": S.loc["diff_vs_e2_macro_f1", "block_ci_low"],
            "diff_ci_high": S.loc["diff_vs_e2_macro_f1", "block_ci_high"],
            "paired_t_p_vs_e2": S.loc["diff_vs_e2_macro_f1", "paired_t_p"],
            "wilcoxon_p_vs_e2": S.loc["diff_vs_e2_macro_f1", "wilcoxon_p"]})
        print(f"\n== {bb} {stage}: PH test macro-F1 {S.loc['ph_macro_f1','mean']:.3f} +- "
              f"{S.loc['ph_macro_f1','sd']:.3f}; EuroSAT val {S.loc['src_macro_f1','mean']:.3f}; "
              f"E3-E2 {S.loc['diff_vs_e2_macro_f1','mean']:+.3f}")

if e2s is not None:
    main_rows.insert(0, {
        "model": "E2: E1 small CNN (zero-shot)", "n_seeds": len(a.seeds),
        "ph_macro_f1": e2s.loc["ph_macro_f1", "mean"], "ph_sd": e2s.loc["ph_macro_f1", "sd"],
        "ph_ci_low": e2s.loc["ph_macro_f1", "block_ci_low"], "ph_ci_high": e2s.loc["ph_macro_f1", "block_ci_high"],
        "src_macro_f1": e2s.loc["src_macro_f1", "mean"], "src_sd": e2s.loc["src_macro_f1", "sd"],
        "drop": e2s.loc["drop_macro_f1", "mean"]})
main = pd.DataFrame(main_rows)
main.to_csv(TABLES / "e3_main_table.csv", index=False)
print("\n" + main.round(3).to_string(index=False))
