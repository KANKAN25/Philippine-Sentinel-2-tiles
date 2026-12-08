"""E8: label audit separating annotation ambiguity from domain shift on PH test tiles.

Joins the locked 508 Philippine test tiles (`split_r1 == "test"` in `ph_tiles/ph_split.csv`)
with `ph_tiles/labels_all.csv` and audits saved 5-seed predictions for:
  - E2 zero-shot small CNN (`results/preds/e2_ph_seed{1..5}.npz`)
  - E5 histogram-matched RGB (`results/preds/e5_ph_hist_seed{1..5}.npz`)
  - E3 ResNet50V2 fine-tuned (`results/preds/e3_resnet50v2_finetune_ph_seed{1..5}.npz`)

Usage (from the repo root):
  python src/e8_label_audit.py

Writes:
  results/tables/e8_summary.csv
  results/tables/e8_by_resolution.csv
  results/tables/e8_by_class_agreement.csv
  results/tables/e8_hint_and_annotator_audit.csv
  results/figures/e8_label_audit.png and results/figures/e8_label_audit.csv
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from evaluate import bootstrap_ci_blocks, f1_vector

warnings.filterwarnings("ignore", "Mean of empty slice")

PH_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation",
    "Industrial", "Residential", "River", "SeaLake",
]

# ESA WorldCover sampling group -> primary target class(es) it was meant to sample
GROUP_TO_PRIMARY = {
    "AnnualCrop": {"AnnualCrop"},
    "Forest": {"Forest"},
    "GrassScrub": {"HerbaceousVegetation"},
    "IndustrialCand": {"Industrial"},
    "BuiltUp": {"Residential"},
    "NarrowWater": {"River"},
    "OpenWater": {"SeaLake"},
}
GROUP_TO_BROAD = {
    "AnnualCrop": {"AnnualCrop"},
    "Forest": {"Forest"},
    "GrassScrub": {"HerbaceousVegetation"},
    "IndustrialCand": {"Industrial", "Residential"},
    "BuiltUp": {"Residential", "Industrial"},
    "NarrowWater": {"River", "SeaLake"},
    "OpenWater": {"SeaLake", "River"},
}


def load_arm(pred_dir, pattern, seeds, expected_tiles):
    """Load 5-seed mapped predictions (N, S) and raw predictions (N, S) aligned to test tiles."""
    zs = [np.load(pred_dir / pattern.format(s=s)) for s in seeds]
    classes = [str(c) for c in zs[0]["classes"]]
    for s, z in zip(seeds, zs):
        assert list(z["tile_file"]) == list(expected_tiles), f"tile order mismatch for {pattern} seed {s}"
    y_true = zs[0]["y_true"].astype(np.int64)
    y_pred_mapped = np.stack([z["y_pred_mapped"].astype(np.int64) for z in zs], axis=1)
    y_pred_raw = np.stack([z["y_pred"].astype(np.int64) for z in zs], axis=1)
    return classes, y_true, y_pred_mapped, y_pred_raw


def subset_acc_and_macro(y_true, y_pred, blocks, mask, k_classes, labels, n_boot=2000, seed=0):
    """5-seed mean/SD and 95% block-bootstrap CI for accuracy and 7-class macro-F1 on a mask."""
    yt = y_true[mask]
    yp = y_pred[mask]
    bl = blocks[mask]
    n_seeds = yp.shape[1]

    seed_acc = np.array([(yp[:, s] == yt).mean() for s in range(n_seeds)], dtype=float)
    seed_mf1 = np.array([f1_vector(yt, yp[:, s], k_classes, labels=labels)[0] for s in range(n_seeds)], dtype=float)

    def metric_fn(yt_b, yp_b):
        acc = np.mean([(yp_b[:, s] == yt_b).mean() for s in range(yp_b.shape[1])])
        mf1 = f1_vector(yt_b, yp_b, k_classes, labels=labels)[0]
        return np.array([acc, mf1], dtype=float)

    b = bootstrap_ci_blocks(yt, yp, bl, metric_fn, n_boot=n_boot, seed=seed)
    return {
        "n_tiles": int(mask.sum()),
        "n_blocks": int(len(np.unique(bl))),
        "acc_mean": float(seed_acc.mean()),
        "acc_sd": float(seed_acc.std(ddof=1)),
        "acc_ci_low": float(b["ci_low"][0]),
        "acc_ci_high": float(b["ci_high"][0]),
        "macro_f1_mean": float(seed_mf1.mean()),
        "macro_f1_sd": float(seed_mf1.std(ddof=1)),
        "macro_f1_ci_low": float(b["ci_low"][1]),
        "macro_f1_ci_high": float(b["ci_high"][1]),
        "seed_acc": seed_acc,
        "seed_mf1": seed_mf1,
    }


def paired_subset_diff(y_true, y_pred, blocks, mask_a, mask_b, k_classes, labels, n_boot=2000, seed=0):
    """Paired block-bootstrap difference (subset A - subset B) for accuracy and macro-F1.

    Resamples all 249 spatial blocks once per replicate and computes metric(A) - metric(B)
    inside the same block resample.
    """
    is_a = mask_a.astype(np.int64)
    is_b = mask_b.astype(np.int64)
    # Pack [y_pred_seed0..4, is_a, is_b] so bootstrap_ci_blocks slices everything together
    packed = np.column_stack([y_pred, is_a, is_b])
    n_seeds = y_pred.shape[1]

    def diff_fn(yt_r, pk_r):
        yp_r = pk_r[:, :n_seeds]
        ma = pk_r[:, n_seeds] == 1
        mb = pk_r[:, n_seeds + 1] == 1
        if ma.sum() == 0 or mb.sum() == 0:
            return np.array([np.nan, np.nan])
        acc_a = np.mean([(yp_r[ma, s] == yt_r[ma]).mean() for s in range(n_seeds)])
        acc_b = np.mean([(yp_r[mb, s] == yt_r[mb]).mean() for s in range(n_seeds)])
        mf1_a = f1_vector(yt_r[ma], yp_r[ma], k_classes, labels=labels)[0]
        mf1_b = f1_vector(yt_r[mb], yp_r[mb], k_classes, labels=labels)[0]
        return np.array([acc_a - acc_b, mf1_a - mf1_b], dtype=float)

    b = bootstrap_ci_blocks(y_true, packed, blocks, diff_fn, n_boot=n_boot, seed=seed)
    return {
        "diff_acc": float(b["point"][0]),
        "diff_acc_ci_low": float(b["ci_low"][0]),
        "diff_acc_ci_high": float(b["ci_high"][0]),
        "diff_mf1": float(b["point"][1]),
        "diff_mf1_ci_low": float(b["ci_low"][1]),
        "diff_mf1_ci_high": float(b["ci_high"][1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="ph_tiles/ph_split.csv")
    ap.add_argument("--labels-all", default="ph_tiles/labels_all.csv")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    pred_dir = Path(args.preds)
    tables_dir = Path("results/tables")
    figs_dir = Path("results/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(args.split)
    test = split[split["split_r1"] == "test"].sort_values("tile_file").reset_index(drop=True)
    labels_all = pd.read_csv(args.labels_all)
    df = test.merge(
        labels_all[["tile_file", "group", "person1", "claude", "final", "resolution"]],
        on="tile_file",
        how="left",
        validate="one_to_one",
    )
    assert df["resolution"].notna().all(), "Missing labels_all match for some test tiles"
    assert (df["label"] == df["final"]).all(), "Mismatch between ph_split.label and labels_all.final"

    arms = [
        ("E2: Small CNN (zero-shot)", "e2_ph_seed{s}.npz"),
        ("E5: RGB hist-match", "e5_ph_hist_seed{s}.npz"),
        ("E3: ResNet50V2 (fine-tuned)", "e3_resnet50v2_finetune_ph_seed{s}.npz"),
    ]

    blocks = df["block"].to_numpy()
    m_all = np.ones(len(df), dtype=bool)
    m_agree = (df["resolution"] == "agree").to_numpy()
    m_disagree = ~m_agree
    m_conflict = df["resolution"].isin(["conflict_old_review", "conflict_claude"]).to_numpy()
    m_one_unsure = df["resolution"].isin(["accepted_person1", "accepted_claude"]).to_numpy()

    summary_rows = []
    res_rows = []
    class_rows = []
    hint_rows = []
    arm_preds = {}

    for arm_name, pattern in arms:
        classes, y_true, y_pred_m, y_pred_raw = load_arm(pred_dir, pattern, args.seeds, df["tile_file"])
        labels_idx = [classes.index(c) for c in PH_CLASSES]
        k_classes = len(classes)
        arm_preds[arm_name] = (classes, y_true, y_pred_m, y_pred_raw)

        subsets = [
            ("all_test", m_all),
            ("agree", m_agree),
            ("disagree_resolved", m_disagree),
            ("one_annotator_unsure", m_one_unsure),
            ("real_class_conflict", m_conflict),
        ]
        sub_stats = {}
        for sub_name, mask in subsets:
            st = subset_acc_and_macro(y_true, y_pred_m, blocks, mask, k_classes, labels_idx, n_boot=args.n_boot, seed=0)
            sub_stats[sub_name] = st
            summary_rows.append({
                "arm": arm_name,
                "subset": sub_name,
                "n_tiles": st["n_tiles"],
                "n_blocks": st["n_blocks"],
                "acc_mean": st["acc_mean"],
                "acc_sd": st["acc_sd"],
                "acc_ci_low": st["acc_ci_low"],
                "acc_ci_high": st["acc_ci_high"],
                "macro_f1_mean": st["macro_f1_mean"],
                "macro_f1_sd": st["macro_f1_sd"],
                "macro_f1_ci_low": st["macro_f1_ci_low"],
                "macro_f1_ci_high": st["macro_f1_ci_high"],
                "diff_vs_disagree_acc": np.nan,
                "diff_acc_ci_low": np.nan,
                "diff_acc_ci_high": np.nan,
                "diff_acc_paired_t_p": np.nan,
                "diff_acc_supported": "",
                "diff_vs_disagree_mf1": np.nan,
                "diff_mf1_ci_low": np.nan,
                "diff_mf1_ci_high": np.nan,
                "diff_mf1_paired_t_p": np.nan,
                "diff_mf1_supported": "",
            })

        # Paired Agree - Disagree comparison
        diff = paired_subset_diff(y_true, y_pred_m, blocks, m_agree, m_disagree, k_classes, labels_idx, n_boot=args.n_boot, seed=0)
        t_acc = stats.ttest_rel(sub_stats["agree"]["seed_acc"], sub_stats["disagree_resolved"]["seed_acc"])
        t_mf1 = stats.ttest_rel(sub_stats["agree"]["seed_mf1"], sub_stats["disagree_resolved"]["seed_mf1"])
        max_acc_sd = max(sub_stats["agree"]["acc_sd"], sub_stats["disagree_resolved"]["acc_sd"])
        max_mf1_sd = max(sub_stats["agree"]["macro_f1_sd"], sub_stats["disagree_resolved"]["macro_f1_sd"])
        acc_sup = ((diff["diff_acc_ci_low"] > 0) or (diff["diff_acc_ci_high"] < 0)) and (abs(diff["diff_acc"]) > max_acc_sd)
        mf1_sup = ((diff["diff_mf1_ci_low"] > 0) or (diff["diff_mf1_ci_high"] < 0)) and (abs(diff["diff_mf1"]) > max_mf1_sd)

        # Attach paired stats onto the "agree" row for this arm
        for r in summary_rows:
            if r["arm"] == arm_name and r["subset"] == "agree":
                r["diff_vs_disagree_acc"] = diff["diff_acc"]
                r["diff_acc_ci_low"] = diff["diff_acc_ci_low"]
                r["diff_acc_ci_high"] = diff["diff_acc_ci_high"]
                r["diff_acc_paired_t_p"] = float(t_acc.pvalue)
                r["diff_acc_supported"] = bool(acc_sup)
                r["diff_vs_disagree_mf1"] = diff["diff_mf1"]
                r["diff_mf1_ci_low"] = diff["diff_mf1_ci_low"]
                r["diff_mf1_ci_high"] = diff["diff_mf1_ci_high"]
                r["diff_mf1_paired_t_p"] = float(t_mf1.pvalue)
                r["diff_mf1_supported"] = bool(mf1_sup)

        # Hint & annotator alignment audit on misclassified tile-seeds
        wrong = y_pred_m != y_true[:, None]
        total_wrong = int(wrong.sum())
        total_tile_seeds = int(wrong.size)
        wrong_on_agree = int(wrong[m_agree].sum())
        wrong_on_disagree = int(wrong[m_disagree].sum())
        wrong_on_conflict = int(wrong[m_conflict].sum())

        match_hint_primary = 0
        match_hint_broad = 0
        match_other_annotator = 0
        disagree_wrong_other_has_real = 0
        hw_pred_wrong = 0
        hw_idx = classes.index("Highway")

        for i in range(len(df)):
            grp = df.loc[i, "group"]
            p1 = df.loc[i, "person1"]
            cl = df.loc[i, "claude"]
            fin = df.loc[i, "final"]
            other_real = set()
            if p1 != fin and p1 != "unsure":
                other_real.add(p1)
            if cl != fin and cl != "unsure":
                other_real.add(cl)
            for s in range(len(args.seeds)):
                if not wrong[i, s]:
                    continue
                pred_name = classes[y_pred_m[i, s]]
                if y_pred_raw[i, s] == hw_idx:
                    hw_pred_wrong += 1
                if pred_name in GROUP_TO_PRIMARY[grp]:
                    match_hint_primary += 1
                if pred_name in GROUP_TO_BROAD[grp]:
                    match_hint_broad += 1
                if m_disagree[i] and other_real:
                    disagree_wrong_other_has_real += 1
                    if pred_name in other_real:
                        match_other_annotator += 1

        hint_rows.append({
            "arm": arm_name,
            "total_tile_seeds": total_tile_seeds,
            "total_errors": total_wrong,
            "error_rate": total_wrong / total_tile_seeds,
            "errors_on_agree": wrong_on_agree,
            "share_errors_on_agree": wrong_on_agree / total_wrong,
            "errors_on_disagree": wrong_on_disagree,
            "share_errors_on_disagree": wrong_on_disagree / total_wrong,
            "errors_on_real_conflict": wrong_on_conflict,
            "share_errors_on_real_conflict": wrong_on_conflict / total_wrong,
            "errors_matching_worldcover_primary": match_hint_primary,
            "share_errors_matching_worldcover_primary": match_hint_primary / total_wrong,
            "errors_matching_worldcover_broad": match_hint_broad,
            "share_errors_matching_worldcover_broad": match_hint_broad / total_wrong,
            "errors_neither_label_nor_hint_broad": total_wrong - match_hint_broad,
            "share_errors_neither_label_nor_hint_broad": (total_wrong - match_hint_broad) / total_wrong,
            "conflict_errors_matching_nonfinal_annotator": match_other_annotator,
            "share_all_errors_matching_nonfinal_annotator": match_other_annotator / total_wrong,
            "highway_raw_errors": hw_pred_wrong,
            "share_errors_highway": hw_pred_wrong / total_wrong,
        })

    # Per-resolution breakdown across all three arms
    res_order = [
        "agree", "accepted_person1", "industrial_rule", "accepted_claude",
        "conflict_old_review", "rechecked", "conflict_claude",
    ]
    _, y_true_e2, yp_e2, _ = arm_preds["E2: Small CNN (zero-shot)"]
    _, _, yp_e5, _ = arm_preds["E5: RGB hist-match"]
    _, _, yp_e3, _ = arm_preds["E3: ResNet50V2 (fine-tuned)"]
    e2_total_err = int((yp_e2 != y_true_e2[:, None]).sum())

    for res_name in res_order:
        m = (df["resolution"] == res_name).to_numpy()
        if m.sum() == 0:
            continue
        e2_accs = [(yp_e2[m, s] == y_true_e2[m]).mean() for s in range(len(args.seeds))]
        e5_accs = [(yp_e5[m, s] == y_true_e2[m]).mean() for s in range(len(args.seeds))]
        e3_accs = [(yp_e3[m, s] == y_true_e2[m]).mean() for s in range(len(args.seeds))]
        e2_err = int((yp_e2[m] != y_true_e2[m, None]).sum())
        res_rows.append({
            "resolution": res_name,
            "n_tiles": int(m.sum()),
            "share_of_test": float(m.mean()),
            "e2_acc_mean": float(np.mean(e2_accs)),
            "e2_acc_sd": float(np.std(e2_accs, ddof=1)),
            "e5_hist_acc_mean": float(np.mean(e5_accs)),
            "e5_hist_acc_sd": float(np.std(e5_accs, ddof=1)),
            "e3_resnet_acc_mean": float(np.mean(e3_accs)),
            "e3_resnet_acc_sd": float(np.std(e3_accs, ddof=1)),
            "e2_errors": e2_err,
            "share_of_e2_errors": e2_err / e2_total_err,
        })

    # Per-class agreement breakdown (E2 & E3)
    for cl in PH_CLASSES:
        mc = (df["label"] == cl).to_numpy()
        mca = mc & m_agree
        mcd = mc & m_disagree
        e2_rec_all = float((yp_e2[mc] == y_true_e2[mc, None]).mean())
        e2_rec_ag = float((yp_e2[mca] == y_true_e2[mca, None]).mean()) if mca.sum() > 0 else np.nan
        e2_rec_dis = float((yp_e2[mcd] == y_true_e2[mcd, None]).mean()) if mcd.sum() > 0 else np.nan
        e3_rec_ag = float((yp_e3[mca] == y_true_e2[mca, None]).mean()) if mca.sum() > 0 else np.nan
        e3_rec_dis = float((yp_e3[mcd] == y_true_e2[mcd, None]).mean()) if mcd.sum() > 0 else np.nan
        err_ag = int((yp_e2[mca] != y_true_e2[mca, None]).sum())
        err_dis = int((yp_e2[mcd] != y_true_e2[mcd, None]).sum())
        err_tot = err_ag + err_dis
        class_rows.append({
            "class": cl,
            "n_test": int(mc.sum()),
            "n_agree": int(mca.sum()),
            "n_disagree": int(mcd.sum()),
            "agree_share": float(mca.sum() / mc.sum()),
            "e2_recall_all": e2_rec_all,
            "e2_recall_agree": e2_rec_ag,
            "e2_recall_disagree": e2_rec_dis,
            "e3_recall_agree": e3_rec_ag,
            "e3_recall_disagree": e3_rec_dis,
            "e2_errors_agree": err_ag,
            "e2_errors_disagree": err_dis,
            "share_class_e2_errors_on_agree": err_ag / err_tot if err_tot > 0 else np.nan,
        })

    df_sum = pd.DataFrame(summary_rows)
    df_res = pd.DataFrame(res_rows)
    df_cls = pd.DataFrame(class_rows)
    df_hint = pd.DataFrame(hint_rows)

    df_sum.to_csv(tables_dir / "e8_summary.csv", index=False)
    df_res.to_csv(tables_dir / "e8_by_resolution.csv", index=False)
    df_cls.to_csv(tables_dir / "e8_by_class_agreement.csv", index=False)
    df_hint.to_csv(tables_dir / "e8_hint_and_annotator_audit.csv", index=False)

    # ---- Figure: 300 dpi two-panel E8 label audit ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    # Panel A: Macro-F1 on Agreed vs Disagreed across E2, E5, E3
    arm_labels = ["E2\nSmall CNN", "E5\nHist-Match", "E3\nResNet50V2"]
    x = np.arange(len(arms))
    w = 0.34
    ag_sub = df_sum[df_sum["subset"] == "agree"].set_index("arm")
    dis_sub = df_sum[df_sum["subset"] == "disagree_resolved"].set_index("arm")
    arm_keys = [a[0] for a in arms]

    ag_means = [ag_sub.loc[k, "macro_f1_mean"] for k in arm_keys]
    ag_lo = [ag_sub.loc[k, "macro_f1_mean"] - ag_sub.loc[k, "macro_f1_ci_low"] for k in arm_keys]
    ag_hi = [ag_sub.loc[k, "macro_f1_ci_high"] - ag_sub.loc[k, "macro_f1_mean"] for k in arm_keys]

    dis_means = [dis_sub.loc[k, "macro_f1_mean"] for k in arm_keys]
    dis_lo = [dis_sub.loc[k, "macro_f1_mean"] - dis_sub.loc[k, "macro_f1_ci_low"] for k in arm_keys]
    dis_hi = [dis_sub.loc[k, "macro_f1_ci_high"] - dis_sub.loc[k, "macro_f1_mean"] for k in arm_keys]

    ax1.bar(x - w / 2, ag_means, w, yerr=[ag_lo, ag_hi], capsize=4,
            color="#2b6cb0", edgecolor="#1a365d", linewidth=0.8,
            label=f"Verbatim agreed (n={int(m_agree.sum())})")
    ax1.bar(x + w / 2, dis_means, w, yerr=[dis_lo, dis_hi], capsize=4,
            color="#dd6b20", edgecolor="#7b341e", linewidth=0.8,
            label=f"Disagreed / resolved (n={int(m_disagree.sum())})")
    ax1.axhline(0.926, color="#4a5568", linestyle="--", linewidth=1.1, label="EuroSAT val (E1, 0.926)")

    for i, (m1, m2) in enumerate(zip(ag_means, dis_means)):
        ax1.text(i - w / 2, m1 + ag_hi[i] + 0.02, f"{m1:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.text(i + w / 2, m2 + dis_hi[i] + 0.02, f"{m2:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=9.5)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("7-Class Macro-F1 (mean over 5 seeds, 95% block CI)", fontsize=9.5)
    ax1.set_title("A. Domain gap persists on cleanly agreed tiles", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8, frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Stacked E2 errors per class (Agreed vs Disagreed)
    df_cls_plot = df_cls.sort_values("e2_errors_agree", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_cls_plot))
    ax2.barh(y, df_cls_plot["e2_errors_agree"], color="#2b6cb0", edgecolor="#1a365d", linewidth=0.7,
             label="Errors on agreed tiles")
    ax2.barh(y, df_cls_plot["e2_errors_disagree"], left=df_cls_plot["e2_errors_agree"],
             color="#dd6b20", edgecolor="#7b341e", linewidth=0.7,
             label="Errors on disagreed/resolved tiles")
    for i, row in df_cls_plot.iterrows():
        tot = row["e2_errors_agree"] + row["e2_errors_disagree"]
        pct = 100.0 * row["share_class_e2_errors_on_agree"]
        ax2.text(tot + 6, i, f"{pct:.0f}% agreed (n={int(row['n_test'])})", va="center", fontsize=8)

    ax2.set_yticks(y)
    ax2.set_yticklabels(df_cls_plot["class"], fontsize=9)
    ax2.set_xlim(0, max(df_cls_plot["e2_errors_agree"] + df_cls_plot["e2_errors_disagree"]) * 1.38)
    ax2.set_xlabel("E2 misclassifications (tile-seeds summed over 5 seeds)", fontsize=9.5)
    ax2.set_title("B. E2 errors split across agreed (52%) vs. disagreed tiles", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8, frameon=True)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(figs_dir / "e8_label_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Save figure backing CSV (Panel A + Panel B tidy export)
    fig_csv_rows = []
    for k in arm_keys:
        for sub_key in ("agree", "disagree_resolved"):
            r = df_sum[(df_sum["arm"] == k) & (df_sum["subset"] == sub_key)].iloc[0]
            fig_csv_rows.append({
                "panel": "A_macro_f1",
                "arm_or_class": k,
                "group": sub_key,
                "n_tiles": int(r["n_tiles"]),
                "value": r["macro_f1_mean"],
                "sd": r["macro_f1_sd"],
                "ci_low": r["macro_f1_ci_low"],
                "ci_high": r["macro_f1_ci_high"],
            })
    for _, r in df_cls.iterrows():
        fig_csv_rows.append({
            "panel": "B_e2_errors",
            "arm_or_class": r["class"],
            "group": "agree_errors",
            "n_tiles": int(r["n_agree"]),
            "value": int(r["e2_errors_agree"]),
            "sd": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        })
        fig_csv_rows.append({
            "panel": "B_e2_errors",
            "arm_or_class": r["class"],
            "group": "disagree_errors",
            "n_tiles": int(r["n_disagree"]),
            "value": int(r["e2_errors_disagree"]),
            "sd": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        })
    pd.DataFrame(fig_csv_rows).to_csv(figs_dir / "e8_label_audit.csv", index=False)

    print("=== E8 SUMMARY ===")
    print(df_sum[["arm", "subset", "n_tiles", "acc_mean", "acc_sd", "macro_f1_mean", "macro_f1_sd",
                  "macro_f1_ci_low", "macro_f1_ci_high", "diff_vs_disagree_mf1", "diff_mf1_ci_low",
                  "diff_mf1_ci_high", "diff_mf1_paired_t_p", "diff_mf1_supported"]].round(3).to_string(index=False))
    print("\n=== BY RESOLUTION ===")
    print(df_res.round(3).to_string(index=False))
    print("\n=== BY CLASS AGREEMENT ===")
    print(df_cls.round(3).to_string(index=False))
    print("\n=== HINT & ANNOTATOR AUDIT ===")
    print(df_hint[["arm", "total_errors", "share_errors_on_agree", "share_errors_on_disagree",
                   "share_errors_on_real_conflict", "share_errors_matching_worldcover_primary",
                   "share_errors_matching_worldcover_broad", "share_errors_neither_label_nor_hint_broad",
                   "share_all_errors_matching_nonfinal_annotator", "share_errors_highway"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
