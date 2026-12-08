"""E8 Grad-CAM error analysis on the 5 saved E1 small CNN models across PH test tiles.

Computes class-discriminative Grad-CAM heatmaps from the last convolutional ReLU layer
prior to GlobalAveragePooling2D across all 5 E1 seeds (`models/e1_smallcnn_rgb_seed{1..5}.keras`)
on the 508 locked Philippine test tiles (`split_r1 == "test"`).

Outputs:
  results/tables/e8_gradcam_stats.csv           (per-class focus stats across all 508 test tiles)
  results/figures/e8_gradcam_failures.png       (300 dpi panel of top failures + correct anchors)
  results/figures/e8_gradcam_failures.csv       (exact metadata + metrics for every shown tile)

Usage (from the repo root, with E1 .keras models in models/):
  python src/e8_gradcam.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
import keras

PH_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation",
    "Industrial", "Residential", "River", "SeaLake",
]


def find_last_conv_relu(model):
    """Return the last spatial (4D output) layer before GlobalAveragePooling2D."""
    last_4d = None
    for layer in model.layers:
        if isinstance(layer, keras.layers.GlobalAveragePooling2D):
            break
        if isinstance(layer, (keras.layers.ReLU, keras.layers.Conv2D)):
            last_4d = layer.name
    if last_4d is None:
        raise ValueError("Could not locate final convolutional activation layer")
    return last_4d


def grad_cam_batch(model, imgs, class_indices, last_layer_name):
    """Compute [0, 1] Grad-CAM heatmaps (N, h, w) for a batch of float32 images."""
    gm = keras.Model(model.inputs, [model.get_layer(last_layer_name).output, model.output])
    x_tf = tf.convert_to_tensor(imgs, dtype=tf.float32)
    idx_tf = tf.convert_to_tensor(class_indices, dtype=tf.int32)
    with tf.GradientTape() as tape:
        conv, preds = gm(x_tf, training=False)
        batch_idx = tf.range(tf.shape(preds)[0])
        scores = tf.gather_nd(preds, tf.stack([batch_idx, idx_tf], axis=1))
    grads = tape.gradient(scores, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(conv * weights, axis=-1))
    max_per_img = tf.reduce_max(cam, axis=(1, 2), keepdims=True)
    cam = cam / (max_per_img + 1e-8)
    return cam.numpy()


def upsample_cam(cam_small, size=(64, 64)):
    """Bilinearly upsample a (h, w) [0, 1] heatmap to (64, 64)."""
    pil = Image.fromarray((np.clip(cam_small, 0.0, 1.0) * 255).astype(np.uint8))
    return np.asarray(pil.resize(size, Image.BILINEAR), dtype=np.float32) / 255.0


def cam_metrics(cam_64):
    """Mean intensity, fraction of pixels >= 0.5 (focus spread), and normalized spatial entropy."""
    mean_val = float(cam_64.mean())
    frac_hi = float((cam_64 >= 0.5).mean())
    s = cam_64.sum()
    if s <= 1e-8:
        ent = 0.0
    else:
        p = cam_64.ravel() / s
        p = p[p > 0]
        ent = float(-np.sum(p * np.log(p)) / np.log(cam_64.size))
    return mean_val, frac_hi, ent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="ph_tiles/ph_split.csv")
    ap.add_argument("--labels-all", default="ph_tiles/labels_all.csv")
    ap.add_argument("--tiles", default="ph_tiles")
    ap.add_argument("--models", default="models")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()

    tables_dir = Path("results/tables")
    figs_dir = Path("results/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(args.split)
    test = split[split["split_r1"] == "test"].sort_values("tile_file").reset_index(drop=True)
    labels_all = pd.read_csv(args.labels_all)
    df = test.merge(
        labels_all[["tile_file", "group", "person1", "claude", "resolution"]],
        on="tile_file",
        how="left",
        validate="one_to_one",
    )

    # Load images (float32 0-255, matching E1/E2)
    imgs = np.stack([
        np.asarray(Image.open(Path(args.tiles) / p).convert("RGB"), dtype=np.float32)
        for p in df["path"]
    ])
    n_tiles = len(df)

    # Load saved E2 predictions to verify model consistency & get per-seed preds/probs
    pred_dir = Path(args.preds)
    zs = [np.load(pred_dir / f"e2_ph_seed{s}.npz") for s in args.seeds]
    classes = [str(c) for c in zs[0]["classes"]]
    y_true = zs[0]["y_true"].astype(np.int64)
    y_pred_raw = np.stack([z["y_pred"].astype(np.int64) for z in zs], axis=1)
    y_pred_mapped = np.stack([z["y_pred_mapped"].astype(np.int64) for z in zs], axis=1)
    probs_all = np.stack([z["probs"].astype(np.float32) for z in zs], axis=1)  # (N, S, 10)

    # Compute Grad-CAM for each seed's predicted class across all 508 test tiles
    cams_64 = np.zeros((n_tiles, len(args.seeds), 64, 64), dtype=np.float32)
    last_layer_used = None
    for si, s in enumerate(args.seeds):
        model_path = Path(args.models) / f"e1_smallcnn_rgb_seed{s}.keras"
        model = keras.models.load_model(model_path)
        last_layer_used = find_last_conv_relu(model)
        # Verify saved model matches e2_ph_seed{s}.npz predictions
        check_probs = model.predict(imgs[:16], batch_size=16, verbose=0)
        assert np.allclose(check_probs, probs_all[:16, si], atol=1e-4), f"seed {s} model mismatch"
        # Batch Grad-CAM in chunks of 64 for low CPU memory
        for start in range(0, n_tiles, 64):
            end = min(start + 64, n_tiles)
            cam_small = grad_cam_batch(model, imgs[start:end], y_pred_raw[start:end, si], last_layer_used)
            for j in range(end - start):
                cams_64[start + j, si] = upsample_cam(cam_small[j], (64, 64))
        print(f"seed {s}: computed Grad-CAM on {n_tiles} tiles (layer={last_layer_used})")

    # Per-tile majority raw prediction & confidence across seeds
    maj_raw = []
    maj_count = []
    maj_prob = []
    n_correct_seeds = []
    for i in range(n_tiles):
        vals, cnts = np.unique(y_pred_raw[i], return_counts=True)
        best_pos = int(np.argmax(cnts))
        cls_idx = int(vals[best_pos])
        maj_raw.append(classes[cls_idx])
        maj_count.append(int(cnts[best_pos]))
        # Mean probability assigned to the majority predicted class across seeds making that prediction
        seed_mask = y_pred_raw[i] == cls_idx
        maj_prob.append(float(probs_all[i, seed_mask, cls_idx].mean()))
        n_correct_seeds.append(int((y_pred_mapped[i] == y_true[i]).sum()))

    df["maj_pred_raw"] = maj_raw
    df["maj_seed_count"] = maj_count
    df["maj_mean_prob"] = maj_prob
    df["n_correct_seeds"] = n_correct_seeds

    # Quantitative Grad-CAM statistics per class (correct vs incorrect tile-seeds)
    stat_rows = []
    per_ts_mean = np.zeros((n_tiles, len(args.seeds)))
    per_ts_hi = np.zeros((n_tiles, len(args.seeds)))
    per_ts_ent = np.zeros((n_tiles, len(args.seeds)))
    for i in range(n_tiles):
        for si in range(len(args.seeds)):
            m, h, e = cam_metrics(cams_64[i, si])
            per_ts_mean[i, si], per_ts_hi[i, si], per_ts_ent[i, si] = m, h, e

    correct_mask = y_pred_mapped == y_true[:, None]
    for cl in PH_CLASSES:
        mc = (df["label"] == cl).to_numpy()
        for outcome_name, om in [("correct", correct_mask), ("incorrect", ~correct_mask)]:
            sel = om[mc]
            n_ts = int(sel.sum())
            if n_ts == 0:
                continue
            stat_rows.append({
                "class": cl,
                "outcome": outcome_name,
                "n_tile_seeds": n_ts,
                "cam_mean_activation": float(per_ts_mean[mc][sel].mean()),
                "cam_frac_ge_0.5": float(per_ts_hi[mc][sel].mean()),
                "cam_spatial_entropy": float(per_ts_ent[mc][sel].mean()),
                "mean_pred_confidence": float(np.max(probs_all[mc], axis=-1)[sel].mean()),
            })
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(tables_dir / "e8_gradcam_stats.csv", index=False)

    # Deterministic selection of 8 top high-confidence failures + 2 correct baseline anchors
    # Criteria: agreed tiles preferred first for clear domain-shift diagnosis; highest maj_seed_count & maj_mean_prob
    def pick_tiles(cond, k=1, prefer_agree=True, exclude=()):
        sub = df[cond & (~df["tile_file"].isin(exclude))].copy()
        if prefer_agree and (sub["resolution"] == "agree").sum() >= k:
            sub = sub[sub["resolution"] == "agree"]
        sub = sub.sort_values(["maj_seed_count", "maj_mean_prob", "tile_file"], ascending=[False, False, True])
        return list(sub.index[:k])

    selected = []
    used_files = set()

    specs = [
        ("SeaLake -> Herbaceous (CEB)", (df["label"] == "SeaLake") & (df["maj_pred_raw"] == "HerbaceousVegetation") & (df["region"] == "CEB"), 1, True),
        ("SeaLake -> Forest (CLZ)", (df["label"] == "SeaLake") & (df["maj_pred_raw"] == "Forest") & (df["region"] == "CLZ"), 1, True),
        ("Herbaceous -> Forest", (df["label"] == "HerbaceousVegetation") & (df["maj_pred_raw"] == "Forest"), 1, True),
        ("Herbaceous -> AnnualCrop", (df["label"] == "HerbaceousVegetation") & (df["maj_pred_raw"].isin(["AnnualCrop", "PermanentCrop"])), 1, True),
        ("River failure (CLZ)", (df["label"] == "River") & (df["n_correct_seeds"] == 0) & (df["region"] == "CLZ"), 1, True),
        ("River failure (disagree)", (df["label"] == "River") & (df["n_correct_seeds"] == 0) & (df["resolution"] != "agree"), 1, False),
        ("AnnualCrop -> Forest", (df["label"] == "AnnualCrop") & (df["maj_pred_raw"] == "Forest"), 1, True),
        ("Residential -> Industrial", (df["label"] == "Residential") & (df["maj_pred_raw"] == "Industrial"), 1, True),
        ("Correct anchor: Industrial", (df["label"] == "Industrial") & (df["n_correct_seeds"] == 5), 1, True),
        ("Correct anchor: SeaLake", (df["label"] == "SeaLake") & (df["n_correct_seeds"] >= 4), 1, True),
    ]

    panel_rows = []
    for tag, cond, k, pref_ag in specs:
        idxs = pick_tiles(cond, k=k, prefer_agree=pref_ag, exclude=used_files)
        if not idxs:
            # Fallback without region restriction if empty
            idxs = pick_tiles((df["n_correct_seeds"] == 0) & (~df["tile_file"].isin(used_files)), k=1, prefer_agree=False)
        for idx in idxs:
            used_files.add(df.loc[idx, "tile_file"])
            selected.append((tag, idx))

    # Build 300 dpi 5x2 panel figure: each item shows RGB | Grad-CAM overlay side by side
    n_items = len(selected)
    nrows, ncols = 5, 2
    fig, axes = plt.subplots(nrows, ncols * 2, figsize=(11.0, 12.2), dpi=300)

    for k_idx, (tag, idx) in enumerate(selected):
        r = k_idx // ncols
        c_base = (k_idx % ncols) * 2
        row = df.loc[idx]
        cls_idx = classes.index(row["maj_pred_raw"])
        # Average Grad-CAM over seeds that produced the majority prediction
        seed_mask = y_pred_raw[idx] == cls_idx
        cam_avg = cams_64[idx, seed_mask].mean(axis=0)
        cam_avg = cam_avg / (cam_avg.max() + 1e-8)
        m_act, f_hi, ent = cam_metrics(cam_avg)

        rgb = imgs[idx].astype(np.uint8)
        ax_rgb = axes[r, c_base]
        ax_cam = axes[r, c_base + 1]

        ax_rgb.imshow(rgb)
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])

        ax_cam.imshow(rgb)
        ax_cam.imshow(cam_avg, cmap="inferno", alpha=0.52, vmin=0, vmax=1)
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])

        is_anchor = tag.startswith("Correct")
        border_col = "#2f855a" if is_anchor else "#c53030"
        for ax_i in (ax_rgb, ax_cam):
            for sp in ax_i.spines.values():
                sp.set_edgecolor(border_col)
                sp.set_linewidth(1.6)

        ax_rgb.set_title(
            f"{tag}\nTrue: {row['label']} ({row['region']}, {row['resolution']})",
            fontsize=7.8, fontweight="bold", pad=3
        )
        ax_cam.set_title(
            f"Pred: {row['maj_pred_raw']} ({row['maj_seed_count']}/5, p={row['maj_mean_prob']:.2f})\n"
            f"CAM area>=0.5: {100*f_hi:.0f}%, H={ent:.2f}",
            fontsize=7.5, pad=3
        )

        panel_rows.append({
            "panel_order": k_idx + 1,
            "case_label": tag,
            "tile_file": row["tile_file"],
            "region": row["region"],
            "block": row["block"],
            "true_class": row["label"],
            "maj_pred_raw": row["maj_pred_raw"],
            "maj_seed_count": int(row["maj_seed_count"]),
            "maj_mean_prob": float(row["maj_mean_prob"]),
            "n_correct_seeds": int(row["n_correct_seeds"]),
            "resolution": row["resolution"],
            "worldcover_group": row["group"],
            "cam_mean_activation": m_act,
            "cam_frac_ge_0.5": f_hi,
            "cam_spatial_entropy": ent,
            "gradcam_layer": last_layer_used,
        })

    fig.suptitle(
        "E8 Grad-CAM Diagnostics on E1 Small CNN (5-Seed Majority Predictions on Philippine Test Tiles)\n"
        "Red border: high-confidence zero-shot misclassifications  |  Green border: high-confidence correct anchors",
        fontsize=10.5, fontweight="bold", y=0.995
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(figs_dir / "e8_gradcam_failures.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    df_panels = pd.DataFrame(panel_rows)
    df_panels.to_csv(figs_dir / "e8_gradcam_failures.csv", index=False)

    print("\n=== GRAD-CAM QUANTITATIVE STATS (ALL 508 PH TEST TILES x 5 SEEDS) ===")
    print(df_stats.round(3).to_string(index=False))
    print("\n=== SELECTED GRAD-CAM FAILURE PANEL ===")
    print(df_panels[["panel_order", "case_label", "tile_file", "maj_pred_raw", "maj_seed_count",
                     "maj_mean_prob", "resolution", "cam_frac_ge_0.5", "cam_spatial_entropy"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
