"""Generate publication-ready figures (300 dpi) and backing CSVs for E4 and E5.

Reads:
  results/tables/e45_{rgb,rgbnir,rgbnirswir}_stretch_val_{summary,per_seed}.csv
  results/tables/e45_rgb_standardise_val_{summary,per_seed}.csv
  results/tables/e45_ph_{summary,per_seed}.csv
  results/tables/e5_ph_{summary,per_seed}.csv

Writes (in results/figures/):
  e4_band_ablation.png        (+ e4_band_ablation_macro.csv, e4_ph_per_class.csv)
  e5_normalisation.png        (+ e5_ph_macro.csv, e5_ph_per_class.csv)

Usage (from the repo root):  python src/make_e45_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES = Path("results/tables")
FIGS = Path("results/figures")
FIGS.mkdir(parents=True, exist_ok=True)

BLUE, TEAL, ORANGE, RED, PURPLE = "#257de0", "#1f9d8b", "#f47230", "#c94a38", "#7c5295"
INK, INK2, GRID = "#191919", "#555555", "#e6e6e6"
PH_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Industrial",
    "Residential", "River", "SeaLake",
]

plt.rcParams.update({
    "font.size": 8.5,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_eu_macro(prefix):
    s = pd.read_csv(TABLES / f"{prefix}_val_summary.csv")
    r = s[s["metric"] == "macro_f1"].iloc[0]
    ps = pd.read_csv(TABLES / f"{prefix}_val_per_seed.csv")["macro_f1"].to_numpy()
    return r, ps


def make_e4_figure():
    ph_sum = pd.read_csv(TABLES / "e45_ph_summary.csv")
    ph_ps = pd.read_csv(TABLES / "e45_ph_per_seed.csv")

    arms = [
        ("RGB",          "e45_rgb_stretch",        "rgb_stretch"),
        ("RGB+NIR",      "e45_rgbnir_stretch",     "rgbnir_stretch"),
        ("RGB+NIR+SWIR", "e45_rgbnirswir_stretch", "rgbnirswir_stretch"),
    ]

    macro_rows = []
    eu_seeds, ph_seeds = [], []
    for label, eu_pref, ph_arm in arms:
        er, eps = read_eu_macro(eu_pref)
        pr = ph_sum[(ph_sum["arm"] == ph_arm) & (ph_sum["metric"] == "macro_f1")].iloc[0]
        pps = ph_ps[ph_ps["arm"] == ph_arm]["macro_f1"].to_numpy()
        eu_seeds.append(eps)
        ph_seeds.append(pps)
        macro_rows.append({
            "band_set": label,
            "eurosat_val_mean": float(er["mean"]),
            "eurosat_val_sd": float(er["sd"]),
            "eurosat_val_ci_low": float(er["block_ci_low"]),
            "eurosat_val_ci_high": float(er["block_ci_high"]),
            "ph_test_mean": float(pr["mean"]),
            "ph_test_sd": float(pr["sd"]),
            "ph_test_ci_low": float(pr["block_ci_low"]),
            "ph_test_ci_high": float(pr["block_ci_high"]),
        })
    macro_df = pd.DataFrame(macro_rows)
    macro_df.to_csv(FIGS / "e4_band_ablation_macro.csv", index=False)

    # Per-class PH F1 table
    cls_rows = []
    for c in PH_CLASSES:
        row = {"class": c}
        for label, _, ph_arm in arms:
            r = ph_sum[(ph_sum["arm"] == ph_arm) & (ph_sum["metric"] == f"f1_{c}")].iloc[0]
            row[f"{label}_mean"] = float(r["mean"])
            row[f"{label}_sd"] = float(r["sd"])
            row[f"{label}_ci_low"] = float(r["block_ci_low"])
            row[f"{label}_ci_high"] = float(r["block_ci_high"])
        cls_rows.append(row)
    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(FIGS / "e4_ph_per_class.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.6), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: EuroSAT val vs PH test macro-F1
    x = np.arange(len(arms))
    w = 0.34
    for off, col, prefix, lab, seeds in (
        (-w / 2, BLUE, "eurosat_val", "EuroSAT val (10 classes)", eu_seeds),
        (w / 2, ORANGE, "ph_test", "Philippine test (7 classes)", ph_seeds),
    ):
        m = macro_df[f"{prefix}_mean"].to_numpy()
        err = [m - macro_df[f"{prefix}_ci_low"].to_numpy(),
               macro_df[f"{prefix}_ci_high"].to_numpy() - m]
        ax1.bar(x + off, m, width=w - 0.03, color=col, label=lab, zorder=2)
        ax1.errorbar(x + off, m, yerr=err, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=3)
        for i, svals in enumerate(seeds):
            jitter = np.linspace(-0.05, 0.05, len(svals))
            ax1.scatter(np.full(len(svals), x[i] + off) + jitter, svals, s=11, color=INK, zorder=4)
            top = max(float(macro_df[f"{prefix}_ci_high"].iloc[i]), float(np.max(svals)))
            ax1.text(x[i] + off, top + 0.022, f"{m[i]:.3f}",
                     ha="center", va="bottom", fontsize=7.5, color=INK)

    ax1.set_xticks(x, [a[0] for a in arms])
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Macro-F1 score (unitless)")
    ax1.yaxis.grid(True, color=GRID, zorder=0)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.8)
    ax1.set_title("A. E4 macro-F1: source vs target (fixed stretch)", fontsize=9.5, loc="left", pad=22)

    # Panel B: Per-class F1 on PH test
    y = np.arange(len(PH_CLASSES))[::-1]
    h = 0.26
    arm_styles = [
        ("RGB", BLUE, h),
        ("RGB+NIR", TEAL, 0.0),
        ("RGB+NIR+SWIR", ORANGE, -h),
    ]
    for label, col, off in arm_styles:
        m = cls_df[f"{label}_mean"].to_numpy()
        err = [m - cls_df[f"{label}_ci_low"].to_numpy(),
               cls_df[f"{label}_ci_high"].to_numpy() - m]
        ax2.barh(y + off, m, height=h - 0.03, color=col, label=label, zorder=2)
        ax2.errorbar(m, y + off, xerr=err, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8, zorder=3)

    ax2.set_yticks(y, PH_CLASSES)
    ax2.set_xlim(0, 0.92)
    ax2.set_xlabel("Per-class F1 on Philippine test (508 tiles; exploratory)")
    ax2.xaxis.grid(True, color=GRID, zorder=0)
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.8)
    ax2.set_title("B. E4 per-class F1 on Philippine test", fontsize=9.5, loc="left", pad=22)

    fig.text(0.01, 0.005,
             "Bars: 5-seed mean; error bars: 95% block-bootstrap CI of the seed mean; dots (Panel A): individual seeds.",
             fontsize=7.2, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGS / "e4_band_ablation.png", dpi=300)
    plt.close(fig)
    print("wrote results/figures/e4_band_ablation.png and CSVs")


def make_e5_figure():
    ph_ms_sum = pd.read_csv(TABLES / "e45_ph_summary.csv")
    ph_ms_ps = pd.read_csv(TABLES / "e45_ph_per_seed.csv")
    e5_sum = pd.read_csv(TABLES / "e5_ph_summary.csv")
    e5_ps = pd.read_csv(TABLES / "e5_ph_per_seed.csv")

    methods = [
        ("Fixed stretch\n(reference)",         "ms", "rgb_stretch",         INK2,   False),
        ("Standardise\n(EuroSAT stats)",       "ms", "rgb_standardise_src", RED,    False),
        ("Mean/std match\n(PH adapt, PNG)",    "e5", "meanstd",             BLUE,   True),
        ("Standardise\n(PH adapt, raw)",       "ms", "rgb_standardise_ph",  TEAL,   True),
        ("Histogram match\n(PH adapt, PNG)",   "e5", "hist",                ORANGE, True),
    ]

    macro_rows, seed_lists = [], []
    for label, src_kind, key, col, supp in methods:
        if src_kind == "ms":
            r = ph_ms_sum[(ph_ms_sum["arm"] == key) & (ph_ms_sum["metric"] == "macro_f1")].iloc[0]
            ps = ph_ms_ps[ph_ms_ps["arm"] == key]["macro_f1"].to_numpy()
        else:
            r = e5_sum[(e5_sum["method"] == key) & (e5_sum["metric"] == "macro_f1")].iloc[0]
            ps = e5_ps[e5_ps["method"] == key]["macro_f1"].to_numpy()
        seed_lists.append(ps)
        macro_rows.append({
            "method": label.replace("\n", " "),
            "key": key,
            "mean": float(r["mean"]),
            "sd": float(r["sd"]),
            "ci_low": float(r["block_ci_low"]),
            "ci_high": float(r["block_ci_high"]),
            "supported_vs_stretch": supp,
        })
    macro_df = pd.DataFrame(macro_rows)
    macro_df.to_csv(FIGS / "e5_ph_macro.csv", index=False)

    # Per-class PH F1 for the 4 key methods
    cls_methods = [
        ("Fixed stretch",            "ms", "rgb_stretch",        INK2),
        ("Mean/std match",           "e5", "meanstd",            BLUE),
        ("Standardise (PH adapt)",   "ms", "rgb_standardise_ph", TEAL),
        ("Histogram match",          "e5", "hist",               ORANGE),
    ]
    cls_rows = []
    for c in PH_CLASSES:
        row = {"class": c}
        for label, src_kind, key, _ in cls_methods:
            if src_kind == "ms":
                r = ph_ms_sum[(ph_ms_sum["arm"] == key) & (ph_ms_sum["metric"] == f"f1_{c}")].iloc[0]
            else:
                r = e5_sum[(e5_sum["method"] == key) & (e5_sum["metric"] == f"f1_{c}")].iloc[0]
            row[f"{label}_mean"] = float(r["mean"])
            row[f"{label}_sd"] = float(r["sd"])
            row[f"{label}_ci_low"] = float(r["block_ci_low"])
            row[f"{label}_ci_high"] = float(r["block_ci_high"])
        cls_rows.append(row)
    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(FIGS / "e5_ph_per_class.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), gridspec_kw={"width_ratios": [1.08, 1.35]})

    # Panel A: Macro-F1 horizontal bars
    y1 = np.arange(len(methods))[::-1]
    m1 = macro_df["mean"].to_numpy()
    err1 = [m1 - macro_df["ci_low"].to_numpy(), macro_df["ci_high"].to_numpy() - m1]
    cols1 = [m[3] for m in methods]
    ax1.barh(y1, m1, height=0.58, color=cols1, zorder=2)
    ax1.errorbar(m1, y1, xerr=err1, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=3)
    for i, svals in enumerate(seed_lists):
        jitter = np.linspace(-0.08, 0.08, len(svals))
        ax1.scatter(svals, np.full(len(svals), y1[i]) + jitter, s=11, color=INK, zorder=4)
        tag = "*" if methods[i][4] else ""
        right = max(float(macro_df["ci_high"].iloc[i]), float(np.max(svals)))
        ax1.text(right + 0.010, y1[i], f"{m1[i]:.3f}{tag}",
                 va="center", ha="left", fontsize=8, fontweight="bold" if methods[i][4] else "normal", color=INK)
    ax1.axvline(m1[0], ls="--", lw=0.8, color=INK2, zorder=1)
    ax1.set_yticks(y1, [m[0] for m in methods])
    ax1.set_xlim(0.25, 0.67)
    ax1.set_xlabel("Philippine test macro-F1 (7 classes, 508 tiles)")
    ax1.xaxis.grid(True, color=GRID, zorder=0)
    ax1.set_title("A. E5 normalisation on Philippine test (RGB)", fontsize=9.5, loc="left", pad=30)

    # Panel B: Per-class F1 on PH test
    y2 = np.arange(len(PH_CLASSES))[::-1]
    h = 0.19
    offs = [1.5 * h, 0.5 * h, -0.5 * h, -1.5 * h]
    for (label, _, _, col), off in zip(cls_methods, offs):
        m = cls_df[f"{label}_mean"].to_numpy()
        err = [m - cls_df[f"{label}_ci_low"].to_numpy(),
               cls_df[f"{label}_ci_high"].to_numpy() - m]
        ax2.barh(y2 + off, m, height=h - 0.02, color=col, label=label, zorder=2)
        ax2.errorbar(m, y2 + off, xerr=err, fmt="none", ecolor=INK, elinewidth=0.65, capsize=1.5, zorder=3)

    ax2.set_yticks(y2, PH_CLASSES)
    ax2.set_xlim(0, 0.92)
    ax2.set_xlabel("Per-class F1 on Philippine test (exploratory)")
    ax2.xaxis.grid(True, color=GRID, zorder=0)
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.6)
    ax2.set_title("B. E5 per-class F1 on Philippine test", fontsize=9.5, loc="left", pad=30)

    fig.text(0.01, 0.005,
             "Bars: 5-seed mean; error bars: 95% block-bootstrap CI; dots (Panel A): seeds. "
             "* = supported gain over fixed stretch (CI excludes 0 and |diff| > max seed sd).",
             fontsize=7.2, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGS / "e5_normalisation.png", dpi=300)
    plt.close(fig)
    print("wrote results/figures/e5_normalisation.png and CSVs")


if __name__ == "__main__":
    make_e4_figure()
    make_e5_figure()
