"""E3: pretrained backbones (MobileNetV2, ResNet50V2, ConvNeXt-Tiny) on EuroSAT RGB 64x64.

Same data, split, batch size, seeds, cache and evaluation code as the E1 baseline
(src/train_baseline.py), so E3 and E1 can be compared directly.

Each seed trains in two stages and saves predictions after each stage:
  frozen    backbone frozen, only the new classification head is trained
  finetune  the last --unfreeze backbone layers are unfrozen (BatchNorm layers stay
            frozen) and trained with a lower learning rate (default 1e-4)

Usage (from the repo root):
  python src/train_e3_transfer.py --data data --backbone mobilenetv2 --seeds 1 2 3
  python src/train_e3_transfer.py --data data --backbone resnet50v2 --seeds 1 2 3

Outputs (names follow E1):
  runs/e3_<backbone>_seed<N>_frozen.csv, ..._finetune.csv       training logs
  results/preds/e3_<backbone>_<stage>_seed<N>_<split>.npz       EuroSAT predictions
  results/tables/e3_<backbone>_<stage>_<split>_{per_seed,summary}.csv
  runs/e3_<backbone>_<split>_meta.json                           settings and versions

Philippine target tiles (run this ONCE, after every decision is final):
  python src/train_e3_transfer.py --data data --backbone mobilenetv2 --seeds 1 2 3 4 5 --ph-dir ph_tiles
The model predicts the 10 EuroSAT classes. For scoring on the Philippine tiles
Pasture is counted as HerbaceousVegetation and PermanentCrop as AnnualCrop; a Highway
prediction is a wrong answer (the target has no Highway class). Macro-F1 is the mean
over the 7 target classes. Outputs:
  results/preds/e3_<backbone>_<stage>_seed<N>_ph.npz
  results/tables/e3_<backbone>_<stage>_ph_{per_seed,summary}.csv
"""
import argparse, json, platform, re
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers
from PIL import Image

from train_baseline import IMG, load_split_csv, load_arrays, make_ds, git_commit
from evaluate import summarize_runs, bootstrap_ci_blocks, bootstrap_ci, f1_vector

TARGET = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Industrial",
          "Residential", "River", "SeaLake"]
MERGE = {"PermanentCrop": "AnnualCrop", "Pasture": "HerbaceousVegetation"}
OTHER = "Highway"                      # predicted by the model, absent from the target
CLASSES8 = TARGET + [OTHER]
K7, K8 = len(TARGET), len(CLASSES8)


# ---------------------------------------------------------------- model
def build_transfer(backbone, n_classes, img=64, weights="imagenet", dropout=0.2):
    """Functional model: uint8-range float input (0-255) -> backbone -> GAP -> Dense."""
    w = None if weights == "none" else weights
    inp = keras.Input(shape=(*IMG, 3))
    x = layers.Resizing(img, img)(inp) if img != IMG[0] else inp
    if backbone == "mobilenetv2":
        base = keras.applications.MobileNetV2(input_shape=(img, img, 3), include_top=False, weights=w)
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)            # expects [-1, 1]
    elif backbone == "resnet50v2":
        base = keras.applications.ResNet50V2(input_shape=(img, img, 3), include_top=False, weights=w)
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)            # expects [-1, 1]
    elif backbone == "convnexttiny":
        base = keras.applications.ConvNeXtTiny(input_shape=(img, img, 3), include_top=False,
                                               weights=w, include_preprocessing=True)  # takes 0-255
    else:
        raise SystemExit(f"unknown backbone {backbone}")
    base.trainable = False
    x = base(x, training=False)          # keeps BatchNorm in inference mode in both stages
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name=f"e3_{backbone}"), base


def unfreeze_top(base, n_layers):
    """Make the last n_layers of the backbone trainable, except BatchNorm layers."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


# ---------------------------------------------------------------- Philippine tiles
def load_ph(ph_dir, split_csv=None, split_col="split_r1", part="test"):
    """Read ph_tiles/labels.csv -> uint8 images, 7-class labels, paths and spatial blocks.

    If split_csv exists, only the rows whose `split_col` equals `part` are kept
    (agreed rule: split_r1 == "test", the test side of the block split).
    """
    ph_dir = Path(ph_dir)
    df = pd.read_csv(ph_dir / "labels.csv")
    bad = sorted(set(df["label"]) - set(TARGET))
    if bad:
        raise SystemExit(f"unexpected labels in {ph_dir / 'labels.csv'}: {bad}")
    if split_csv:
        sp = pd.read_csv(split_csv)
        df = df.merge(sp[["tile_file", split_col]], on="tile_file", how="left")
        if df[split_col].isna().any():
            raise SystemExit(f"{df[split_col].isna().sum()} tiles in labels.csv are not in {split_csv}")
        df = df[df[split_col] == part].reset_index(drop=True)
        print(f"Philippine split: {split_csv} [{split_col} == {part}] -> {len(df)} tiles")
    x = np.empty((len(df), *IMG, 3), dtype=np.uint8)
    for i, rel in enumerate(df["path"]):
        with Image.open(ph_dir / rel) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr.shape[:2] != IMG:
            raise SystemExit(f"{rel} has shape {arr.shape}, expected {IMG}")
        x[i] = arr
    y = np.array([TARGET.index(c) for c in df["label"]], dtype="int32")
    # spatial block = 8x8 tiles (512 px) of the same scene, from r<row>_c<col> in the file name
    blocks = []
    for name, region in zip(df["tile_file"], df["region"]):
        m = re.search(r"_r(\d+)_c(\d+)", name)
        blocks.append(f"{region}_{int(m.group(1)) // 512}_{int(m.group(2)) // 512}")
    return x, y, df["path"].to_numpy().astype(str), np.array(blocks)


def class_map(model_classes):
    """Index of each EuroSAT class in CLASSES8 (Pasture, PermanentCrop merged; Highway last)."""
    return np.array([CLASSES8.index(MERGE.get(c, c)) if MERGE.get(c, c) in CLASSES8 else K8 - 1
                     for c in model_classes])


def ph_metric(yt, yp):
    """[macro-F1 over the 7 target classes, F1 of each target class]; Highway excluded."""
    per = f1_vector(yt, yp, K8)[1:1 + K7]
    return np.concatenate([[np.nanmean(per)], per])


def ph_summarize(pred_files, n_boot=2000):
    """Per-seed and across-seed tables for the Philippine predictions (block bootstrap)."""
    runs = []
    for f in pred_files:
        runs.append((int(re.search(r"seed(\d+)_", str(f)).group(1)), np.load(f)))
    runs.sort(key=lambda r: r[0])
    y_true, blocks = runs[0][1]["y_true"], runs[0][1]["block"]
    cols = ["macro_f1"] + [f"f1_{c}" for c in TARGET]
    macro = lambda yt, yp: ph_metric(yt, yp)[0]

    rows = []
    for seed, z in runs:
        yp = z["y_pred"]
        b = bootstrap_ci_blocks(y_true, yp, blocks, macro, n_boot=n_boot, seed=seed)
        row = {"seed": seed, "accuracy": float((yp == y_true).mean()), "macro_f1": b["point"],
               "ci_low": b["ci_low"], "ci_high": b["ci_high"],
               "highway_predicted": int((yp == K8 - 1).sum())}
        row.update(dict(zip(cols[1:], ph_metric(y_true, yp)[1:])))
        rows.append(row)
    per_seed = pd.DataFrame(rows)

    stacked = np.stack([z["y_pred"] for _, z in runs], axis=1)
    b = bootstrap_ci_blocks(y_true, stacked, blocks, ph_metric, n_boot=n_boot, seed=0)
    summary = pd.DataFrame({
        "metric": cols, "mean": per_seed[cols].mean().values, "sd": per_seed[cols].std(ddof=1).values,
        "n_seeds": len(per_seed), "block_ci_low": b["ci_low"], "block_ci_high": b["ci_high"],
        "n_blocks": len(np.unique(blocks)), "n_tiles": len(y_true)})
    return per_seed, summary


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split-csv", default="data_card/splits.csv")
    ap.add_argument("--backbone", default="mobilenetv2",
                    choices=["mobilenetv2", "resnet50v2", "convnexttiny"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs-frozen", type=int, default=10)
    ap.add_argument("--epochs-ft", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5, help="early stopping on val loss (E1 uses 5)")
    ap.add_argument("--lr-frozen", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--unfreeze", type=int, default=30, help="backbone layers to unfreeze in stage 2")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--img", type=int, default=64, help="input size fed to the backbone (64 = no resize)")
    ap.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    ap.add_argument("--eval-split", default="val", choices=["val", "test"],
                    help="Keep 'val' until all decisions are made; 'test' is used once.")
    ap.add_argument("--ph-dir", default=None, help="ph_tiles folder; score the Philippine tiles (once)")
    ap.add_argument("--ph-split", default="ph_tiles/ph_split.csv", help="block split file; use '' to score all tiles")
    ap.add_argument("--ph-col", default="split_r1")
    ap.add_argument("--ph-part", default="test", help="which side of the split to score")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    df = load_split_csv(args.split_csv, args.data)
    for d in ("runs", "models", "results/tables", "results/preds"):
        Path(d).mkdir(parents=True, exist_ok=True)

    classes = sorted(str(c) for c in df["label"].unique())
    x_tr, y_tr = load_arrays(df, "train", classes, args.data)
    x_va, y_va = load_arrays(df, "val", classes, args.data)
    x_ev, y_ev = (x_va, y_va) if args.eval_split == "val" else load_arrays(df, "test", classes, args.data)
    ev_rows = df[df["split"] == args.eval_split]
    ev_path = ev_rows["path"].to_numpy().astype(str)
    ev_block = ev_rows["block"].to_numpy().astype(str)
    print(f"{len(classes)} classes | train {len(x_tr)} | val {len(x_va)} | "
          f"eval ({args.eval_split}) {len(x_ev)}")

    val_ds = make_ds(x_va, y_va, args.batch)
    eval_ds = make_ds(x_ev, y_ev, args.batch)

    ph = None
    if args.ph_dir:
        x_ph, y_ph, ph_path, ph_block = load_ph(args.ph_dir, args.ph_split or None, args.ph_col, args.ph_part)
        ph = (make_ds(x_ph, y_ph, args.batch), y_ph, ph_path, ph_block)
        cmap = class_map(classes)
        print(f"Philippine tiles: {len(x_ph)} | classes map: "
              f"{dict(zip(classes, [CLASSES8[i] for i in cmap]))}")

    bb = args.backbone
    cbs = lambda: [keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)]

    def save_stage(model, stage, seed):
        name = f"e3_{bb}_{stage}_seed{seed}"
        probs = model.predict(eval_ds, verbose=0)
        np.savez(f"results/preds/{name}_{args.eval_split}.npz", y_true=y_ev, y_pred=probs.argmax(1),
                 probs=probs, classes=np.array(classes), path=ev_path, block=ev_block)
        if ph is not None:
            ds, y, p, blk = ph
            pr = model.predict(ds, verbose=0)
            mp = np.zeros((len(pr), K8), dtype="float32")
            for j, m in enumerate(cmap):
                mp[:, m] += pr[:, j]
            np.savez(f"results/preds/{name}_ph.npz", y_true=y, y_pred=cmap[pr.argmax(1)],
                     probs=mp, classes=np.array(CLASSES8), path=p, block=blk)
        print(f"seed {seed} [{stage}]: saved predictions")

    for seed in args.seeds:
        keras.utils.set_random_seed(seed)
        train_ds = make_ds(x_tr, y_tr, args.batch, shuffle=True, seed=seed)
        model, base = build_transfer(bb, len(classes), args.img, args.weights)

        # stage 1: frozen backbone
        model.compile(optimizer=keras.optimizers.Adam(args.lr_frozen),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_frozen, verbose=2,
                  callbacks=cbs() + [keras.callbacks.CSVLogger(f"runs/e3_{bb}_seed{seed}_frozen.csv")])
        save_stage(model, "frozen", seed)

        # stage 2: unfreeze the top of the backbone, lower learning rate
        unfreeze_top(base, args.unfreeze)
        model.compile(optimizer=keras.optimizers.Adam(args.lr_ft),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_ft, verbose=2,
                  callbacks=cbs() + [keras.callbacks.CSVLogger(f"runs/e3_{bb}_seed{seed}_finetune.csv")])
        save_stage(model, "finetune", seed)
        model.save(f"models/e3_{bb}_finetune_seed{seed}.keras")

    # tables from every prediction file present (so seeds can be run in separate calls)
    for stage in ("frozen", "finetune"):
        files = sorted(Path("results/preds").glob(f"e3_{bb}_{stage}_seed*_{args.eval_split}.npz"))
        per_seed, summary = summarize_runs(files, n_boot=args.n_boot)
        tag = f"e3_{bb}_{stage}_{args.eval_split}"
        per_seed.to_csv(f"results/tables/{tag}_per_seed.csv", index=False)
        summary.to_csv(f"results/tables/{tag}_summary.csv", index=False)
        print(f"\n{bb} {stage} on EuroSAT {args.eval_split}:")
        print(summary[["metric", "mean", "sd", "block_ci_low", "block_ci_high"]].round(3).to_string(index=False))
        if ph is not None:
            pf = sorted(Path("results/preds").glob(f"e3_{bb}_{stage}_seed*_ph.npz"))
            ps, sm = ph_summarize(pf, n_boot=args.n_boot)
            ps.to_csv(f"results/tables/e3_{bb}_{stage}_ph_per_seed.csv", index=False)
            sm.to_csv(f"results/tables/e3_{bb}_{stage}_ph_summary.csv", index=False)
            print(f"\n{bb} {stage} on Philippine tiles:")
            print(sm[["metric", "mean", "sd", "block_ci_low", "block_ci_high"]].round(3).to_string(index=False))

    Path(f"runs/e3_{bb}_{args.eval_split}_meta.json").write_text(json.dumps({
        "backbone": bb, "weights": args.weights, "seeds": args.seeds,
        "epochs_frozen": args.epochs_frozen, "epochs_finetune": args.epochs_ft,
        "lr_frozen": args.lr_frozen, "lr_finetune": args.lr_ft, "unfrozen_layers": args.unfreeze,
        "batch": args.batch, "input_size": args.img, "classes": classes,
        "split_csv": str(args.split_csv), "data": str(args.data), "eval_split": args.eval_split,
        "patience": args.patience, "philippine_tiles": args.ph_dir,
        "ph_split": [args.ph_split, args.ph_col, args.ph_part] if args.ph_dir else None, "git_commit": git_commit(),
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "keras": keras.__version__}, indent=2))


if __name__ == "__main__":
    main()
