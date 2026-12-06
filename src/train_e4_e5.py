"""E4 (band choice) and E5 (normalisation): small CNN on EuroSAT MS tiles, one run per seed.

Usage (from the repo root), e.g.
  python src/train_e4_e5.py --ms-root C:/path/EuroSAT_MS --bands RGB --norm stretch --seeds 1 2 3 4 5
  python src/train_e4_e5.py --ms-root ... --bands RGB+NIR --norm stretch --seeds 1 2 3 4 5
  python src/train_e4_e5.py --ms-root ... --bands RGB+NIR+SWIR --norm stretch --seeds 1 2 3 4 5
  python src/train_e4_e5.py --ms-root ... --bands RGB --norm standardise --seeds 1 2 3 4 5

Same model, optimiser, epochs, early stopping and seeds handling as train_baseline.py (E1);
the only things that change are the input bands (E4) and the input scaling (E5).
--ms-root is the folder with the EuroSAT_MS class folders (<ms-root>/<label>/<stem>.tif).
splits.csv is read as in E1 (only the file stem is taken from `path`).

Saves, per seed, results/preds/e45_<bands>_<norm>_seed<N>_<split>.npz (same keys as E1's
prediction files, so evaluate.summarize_runs and compare_runs.py read them), and the tables
results/tables/e45_<bands>_<norm>_<split>_{seed<N>,per_seed,summary}.csv.
"""
import argparse, json, platform
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import keras

from common import small_cnn
from data_ms import BAND_SETS, slug, load_raw, normalise, fit_standardiser, save_stats
from evaluate import summarize_runs


def make_ds(x, y, batch=64, shuffle=False, seed=1):
    """Same as train_baseline.make_ds (float32 batches)."""
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms-root", required=True)
    ap.add_argument("--split-csv", default="data_card/splits.csv")
    ap.add_argument("--bands", default="RGB", choices=list(BAND_SETS))
    ap.add_argument("--norm", default="stretch", choices=["stretch", "standardise"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval-split", default="val", choices=["val", "test"],
                    help="Keep 'val' until all decisions are made; 'test' is used once.")
    ap.add_argument("--cache", default="data/_cache_ms")
    args = ap.parse_args()

    run = f"e45_{slug(args.bands)}_{args.norm}"
    df = pd.read_csv(args.split_csv)
    for d in ("runs", "models", "results/tables", "results/preds"):
        Path(d).mkdir(parents=True, exist_ok=True)

    classes = sorted(str(c) for c in df["label"].unique())
    y = {s: np.array([classes.index(c) for c in df[df["split"] == s]["label"]], dtype="int32")
         for s in ("train", "val", args.eval_split)}
    raw = {s: load_raw(df, s, args.bands, args.ms_root, args.cache)
           for s in dict.fromkeys(("train", "val", args.eval_split))}

    stats = fit_standardiser(raw["train"]) if args.norm == "standardise" else None
    if stats:
        save_stats(stats, f"results/tables/{run}_norm_stats.json")
    x = {s: normalise(a, args.norm, stats) for s, a in raw.items()}
    del raw

    ev_rows = df[df["split"] == args.eval_split]
    ev_path = ev_rows["path"].to_numpy().astype(str)
    ev_block = ev_rows["block"].to_numpy().astype(str)
    n_ch = x["train"].shape[-1]
    print(f"{run}: {n_ch} channels | train {len(x['train'])} | val {len(x['val'])} | "
          f"eval ({args.eval_split}) {len(x[args.eval_split])}")

    val_ds = make_ds(x["val"], y["val"], args.batch)
    eval_ds = make_ds(x[args.eval_split], y[args.eval_split], args.batch)

    for seed in args.seeds:
        keras.utils.set_random_seed(seed)
        name = f"{run}_seed{seed}"
        train_ds = make_ds(x["train"], y["train"], args.batch, shuffle=True, seed=seed)
        model = small_cnn((64, 64, n_ch), len(classes), rescale=(args.norm == "stretch"))
        model.compile(optimizer=keras.optimizers.Adam(args.lr),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2,
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                                           restore_best_weights=True),
                             keras.callbacks.CSVLogger(f"runs/{name}.csv")])
        model.save(f"models/{name}.keras")
        probs = model.predict(eval_ds, verbose=0)
        np.savez(f"results/preds/{name}_{args.eval_split}.npz",
                 y_true=y[args.eval_split], y_pred=probs.argmax(1), probs=probs,
                 classes=np.array(classes), path=ev_path, block=ev_block)
        print(f"seed {seed}: saved results/preds/{name}_{args.eval_split}.npz")

    files = sorted(Path("results/preds").glob(f"{run}_seed*_{args.eval_split}.npz"))
    per_seed, summary = summarize_runs(files)
    tag = f"{run}_{args.eval_split}"
    for _, row in per_seed.iterrows():
        row.to_frame().T.to_csv(f"results/tables/{tag}_seed{int(row['seed'])}.csv", index=False)
    per_seed.to_csv(f"results/tables/{tag}_per_seed.csv", index=False)
    summary.to_csv(f"results/tables/{tag}_summary.csv", index=False)
    print(per_seed.round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))

    Path(f"runs/{tag}_meta.json").write_text(json.dumps({
        "bands": BAND_SETS[args.bands], "norm": args.norm, "norm_stats": stats,
        "seeds_in_summary": per_seed["seed"].tolist(), "epochs": args.epochs, "lr": args.lr,
        "batch": args.batch, "classes": classes, "split_csv": str(args.split_csv),
        "ms_root": str(args.ms_root), "eval_split": args.eval_split,
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "keras": keras.__version__}, indent=2))


if __name__ == "__main__":
    main()
