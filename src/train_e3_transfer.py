"""E3: pretrained backbones (MobileNetV2, ResNet50V2, ConvNeXt-Tiny) on EuroSAT RGB 64x64.

Same data, split, batch size, seeds, cache and early stopping as the E1 baseline
(src/train_baseline.py), so E3 and E1 can be compared seed by seed.

Each seed trains in two stages and saves predictions after each stage:
  frozen    backbone frozen, only the new classification head is trained
  finetune  the last --unfreeze backbone layers are unfrozen (BatchNorm layers stay
            frozen) and trained with a lower learning rate (default 1e-4)

Usage (from the repo root):
  python src/train_e3_transfer.py --data data --backbone mobilenetv2 --ph-dir ph_tiles
  python src/train_e3_transfer.py --data data --backbone resnet50v2  --ph-dir ph_tiles
then
  python src/e3_eval.py            # tables with the agreed scoring, paired against E2/E1

Outputs:
  runs/e3_<bb>_seed<N>_<stage>.csv                         training logs (epochs actually used)
  results/preds/e3_<bb>_<stage>_seed<N>_val.npz            EuroSAT val predictions (E1 format)
  results/preds/e3_<bb>_<stage>_ph_seed<N>.npz             Philippine test predictions (E2 format:
        y_true, y_pred, y_pred_mapped, probs, classes, ph_classes, tile_file, path, region, block)
  results/tables/e3_<bb>_<stage>_val_{per_seed,summary}.csv  10-class EuroSAT val tables (as E1)
  runs/e3_<bb>_<split>_meta.json                           settings and versions

Philippine test set (agreed): ph_tiles/ph_split.csv rows with split_r1 == "test", sorted by
tile_file (508 tiles); adapt tiles are never read. Scoring (agreed, in e3_eval.py): 10-way
argmax, Pasture -> HerbaceousVegetation, PermanentCrop -> AnnualCrop, a Highway prediction
is wrong, macro-F1 over the 7 PH classes.
"""
import argparse, json, platform
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers
from PIL import Image

from train_baseline import IMG, load_split_csv, load_arrays, make_ds, git_commit
from evaluate import summarize_runs

PH_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Industrial",
              "Residential", "River", "SeaLake"]


# ---------------------------------------------------------------- model
def build_transfer(backbone, n_classes, img=64, weights="imagenet", dropout=0.2):
    """Functional model: 0-255 float input -> backbone -> GAP -> Dropout -> Dense softmax."""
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


# ---------------------------------------------------------------- Philippine test tiles
def load_ph(ph_dir, split_csv, split_col, part, classes):
    """Test tiles from ph_split.csv (split_col == part), sorted by tile_file as in E2."""
    ph_dir = Path(ph_dir)
    sp = pd.read_csv(split_csv)
    df = sp[sp[split_col] == part].sort_values("tile_file").reset_index(drop=True)
    bad = sorted(set(df["label"]) - set(PH_CLASSES))
    if bad:
        raise SystemExit(f"unexpected labels in {split_csv}: {bad}")
    x = np.empty((len(df), *IMG, 3), dtype=np.uint8)
    for i, rel in enumerate(df["path"]):
        with Image.open(ph_dir / rel) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr.shape[:2] != IMG:
            raise SystemExit(f"{rel} has shape {arr.shape}, expected {IMG}")
        x[i] = arr
    y = np.array([classes.index(c) for c in df["label"]], dtype=np.int64)   # 10-class index
    print(f"Philippine split: {split_csv} [{split_col} == {part}] -> {len(df)} tiles "
          f"in {df['block'].nunique()} blocks")
    return x, y, df


def class_map(classes):
    """MAP[i] = index of the class that EuroSAT class i counts as (Highway stays Highway)."""
    m = np.arange(len(classes))
    m[classes.index("Pasture")] = classes.index("HerbaceousVegetation")
    m[classes.index("PermanentCrop")] = classes.index("AnnualCrop")
    return m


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
    ap.add_argument("--ph-dir", default=None, help="ph_tiles folder; also predict the Philippine test tiles")
    ap.add_argument("--ph-split", default="ph_tiles/ph_split.csv")
    ap.add_argument("--ph-col", default="split_r1")
    ap.add_argument("--ph-part", default="test", help="which side of the split to predict")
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
        x_ph, y_ph, ph_df = load_ph(args.ph_dir, args.ph_split, args.ph_col, args.ph_part, classes)
        ph = (make_ds(x_ph, np.zeros(len(x_ph), dtype="int32"), args.batch), y_ph, ph_df)
        MAP = class_map(classes)

    bb = args.backbone
    cbs = lambda: [keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                 restore_best_weights=True)]

    def save_stage(model, stage, seed):
        name = f"e3_{bb}_{stage}_seed{seed}"
        probs = model.predict(eval_ds, verbose=0)
        np.savez(f"results/preds/{name}_{args.eval_split}.npz", y_true=y_ev, y_pred=probs.argmax(1),
                 probs=probs, classes=np.array(classes), path=ev_path, block=ev_block)
        if ph is not None:
            ds, y, d = ph
            pr = model.predict(ds, verbose=0)
            yp = pr.argmax(1)
            np.savez(f"results/preds/e3_{bb}_{stage}_ph_seed{seed}.npz",
                     y_true=y, y_pred=yp, y_pred_mapped=MAP[yp], probs=pr,
                     classes=np.array(classes), ph_classes=np.array(PH_CLASSES),
                     tile_file=d["tile_file"].to_numpy(str), path=d["path"].to_numpy(str),
                     region=d["region"].to_numpy(str), block=d["block"].to_numpy(str))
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

    # 10-class EuroSAT tables (same as E1), from every prediction file present
    for stage in ("frozen", "finetune"):
        files = sorted(Path("results/preds").glob(f"e3_{bb}_{stage}_seed*_{args.eval_split}.npz"))
        per_seed, summary = summarize_runs(files, n_boot=args.n_boot)
        tag = f"e3_{bb}_{stage}_{args.eval_split}"
        per_seed.to_csv(f"results/tables/{tag}_per_seed.csv", index=False)
        summary.to_csv(f"results/tables/{tag}_summary.csv", index=False)
        print(f"\n{bb} {stage} on EuroSAT {args.eval_split} (10 classes):")
        print(summary[["metric", "mean", "sd", "block_ci_low", "block_ci_high"]].round(3).to_string(index=False))
    if ph is not None:
        print("\nPhilippine predictions saved. Now run:  python src/e3_eval.py")

    Path(f"runs/e3_{bb}_{args.eval_split}_meta.json").write_text(json.dumps({
        "backbone": bb, "weights": args.weights, "seeds": args.seeds,
        "epochs_frozen_cap": args.epochs_frozen, "epochs_finetune_cap": args.epochs_ft,
        "patience": args.patience, "lr_frozen": args.lr_frozen, "lr_finetune": args.lr_ft,
        "unfrozen_layers": args.unfreeze, "batch": args.batch, "input_size": args.img,
        "classes": classes, "split_csv": str(args.split_csv), "data": str(args.data),
        "eval_split": args.eval_split, "philippine_tiles": args.ph_dir,
        "ph_split": [args.ph_split, args.ph_col, args.ph_part] if args.ph_dir else None,
        "git_commit": git_commit(), "python": platform.python_version(),
        "tensorflow": tf.__version__, "keras": keras.__version__}, indent=2))


if __name__ == "__main__":
    main()
