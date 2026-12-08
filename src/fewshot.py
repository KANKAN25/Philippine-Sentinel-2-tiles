"""Shared code for E6 (few-shot) and E7 (region-to-region): data, fine-tuning, scoring.

Scoring is the E2 protocol: 10-way argmax, Pasture -> HerbaceousVegetation,
PermanentCrop -> AnnualCrop, Highway stays Highway (wrong); macro-F1 over the 7 PH classes.
Training settings are fixed in E6_E7_hypotheses.md and are not tuned on the test set.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from evaluate import f1_vector

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial", "Pasture",
           "PermanentCrop", "Residential", "River", "SeaLake"]           # E1 order (sorted)
PH_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Industrial",
              "Residential", "River", "SeaLake"]
LABELS = [CLASSES.index(c) for c in PH_CLASSES]
K = len(CLASSES)
MAP = np.arange(K)
MAP[CLASSES.index("Pasture")] = CLASSES.index("HerbaceousVegetation")
MAP[CLASSES.index("PermanentCrop")] = CLASSES.index("AnnualCrop")
COLS = ["macro_f1"] + [f"f1_{c}" for c in PH_CLASSES]

# fixed training settings (see E6_E7_hypotheses.md)
STEPS, BATCH = 150, 16
LR = {"full": 1e-4, "head": 1e-3}


def f1v(y_true, y_pred_raw):
    """[macro, 7 per-class] F1 after the E2 mapping. y_pred_raw is the 10-way argmax."""
    return f1_vector(y_true, MAP[np.asarray(y_pred_raw)], K, labels=LABELS)


def load_split(path="ph_tiles/ph_split.csv", tiles="ph_tiles"):
    """All PH tiles sorted by tile_file (E2 order), with images (float32 0-255) and labels."""
    df = pd.read_csv(path).sort_values("tile_file").reset_index(drop=True)
    x = np.stack([np.asarray(Image.open(Path(tiles) / p).convert("RGB"), dtype=np.float32)
                  for p in df["path"]])
    assert x.shape[1:] == (64, 64, 3), x.shape
    y = np.array([CLASSES.index(l) for l in df["label"]], dtype=np.int64)
    return df, x, y


def nested_sample(df, idx_pool, seed):
    """One random order of the pool tiles within each class; the first k of a class form the
    k-shot sample, so smaller k are subsets of larger k."""
    rng = np.random.default_rng(seed)
    order = {}
    for c in PH_CLASSES:
        members = np.array([i for i in idx_pool if df.at[i, "label"] == c])
        order[c] = members[rng.permutation(len(members))]
    return order


def take(order, k):
    """Indices of the first k tiles per class (all of a class if it has fewer; k=None -> all)."""
    return np.concatenate([o if k is None else o[:k] for o in order.values()])


def _augment(xb, rng):
    flip = rng.random(len(xb)) < 0.5
    xb = np.where(flip[:, None, None, None], xb[:, :, ::-1], xb)
    rot = rng.integers(0, 4, len(xb))
    return np.stack([np.rot90(a, r, axes=(0, 1)) for a, r in zip(xb, rot)])


def fine_tune(model_path, x, y, mode, seed):
    """Load an E1 model and adapt it on (x, y) for STEPS steps. mode: 'full' or 'head'."""
    import keras
    keras.utils.set_random_seed(seed)
    model = keras.models.load_model(model_path)
    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False                   # BN in inference mode (tiny batches)
        elif mode == "head":
            layer.trainable = isinstance(layer, keras.layers.Dense)
    model.compile(optimizer=keras.optimizers.Adam(LR[mode]),
                  loss="sparse_categorical_crossentropy")
    rng = np.random.default_rng(seed)
    # class-balanced sampling: every class equally likely in each batch
    counts = {c: np.sum(y == c) for c in np.unique(y)}
    w = np.array([1.0 / counts[c] for c in y]); w /= w.sum()
    for _ in range(STEPS):
        b = rng.choice(len(x), BATCH, replace=True, p=w)
        model.train_on_batch(_augment(x[b], rng), y[b])
    return model


def predict(model, x):
    return model.predict(x, batch_size=256, verbose=0)


# ---- block bootstrap (same scheme as E2: blocks resampled once per replicate, shared by
#      every arm and seed, so differences are paired) ------------------------------------
def boot_indices(blocks, n_boot, seed):
    _, inv = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(inv == b) for b in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([members[b] for b in rng.choice(len(members), len(members))])


def seed_mean_f1(y_true, pred_stack, idx=None):
    """Mean over seeds of [macro, per-class] F1. pred_stack: tiles x seeds (raw argmax)."""
    if idx is not None:
        y_true, pred_stack = y_true[idx], pred_stack[idx]
    return np.nanmean([f1v(y_true, pred_stack[:, j]) for j in range(pred_stack.shape[1])], 0)


def boot_reps(y_true, arms, blocks, n_boot=2000, seed=0):
    """dict arm -> (n_boot x 8) replicates of the seed-mean F1 vector, same resamples for all."""
    out = {a: [] for a in arms}
    for idx in boot_indices(blocks, n_boot, seed):
        for a, stack in arms.items():
            out[a].append(seed_mean_f1(y_true, stack, idx))
    return {a: np.asarray(v) for a, v in out.items()}


def ci(R):
    return np.nanpercentile(R, [2.5, 97.5], axis=0)
