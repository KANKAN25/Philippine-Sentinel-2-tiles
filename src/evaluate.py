# evaluate.py - metrics with uncertainty (use on the TEST set once, after all decisions)
import numpy as np
from sklearn.metrics import f1_score, recall_score, confusion_matrix, classification_report


def predict_all(model, ds):
    """Returns y_true, y_pred, probs for a (images, labels) tf.data.Dataset."""
    y, p = [], []
    for xb, yb in ds:
        p.append(model.predict(xb, verbose=0))
        y.append(yb.numpy())
    probs = np.concatenate(p)
    return np.concatenate(y), probs.argmax(1), probs


def bootstrap_ci(y_true, y_pred, metric, n_boot=2000, seed=0, alpha=0.05):
    """Tile-level percentile bootstrap (resamples single tiles). Returns (point, low, high).

    Kept for comparison only: tiles in the same spatial block are correlated, so this
    understates the uncertainty. Use bootstrap_ci_blocks for reported CIs.
    Works for scalar or vector-valued metrics (low/high then have the metric's shape).
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    vals = [metric(y_true[b], y_pred[b])
            for b in (rng.choice(idx, size=len(idx), replace=True) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return metric(y_true, y_pred), lo, hi


def bootstrap_ci_blocks(y_true, y_pred, blocks, metric, n_boot=2000, seed=0, alpha=0.05):
    """Block bootstrap: resample whole spatial blocks with replacement, recompute the metric.

    blocks: one block id per tile (the `block` column of data_card/splits.csv).
    Each replicate draws as many blocks as there are distinct blocks, with replacement,
    and takes every tile of each drawn block. y_pred may be 2-D (tiles x seeds) as long
    as `metric` handles that; rows are indexed together with y_true.

    The metric may return a scalar or a 1-D array. A replicate where a value is NaN
    (e.g. a class with no true tiles in that resample) is left out for that value only.

    Returns a dict with arrays/scalars of the metric's shape:
      point   metric on the full data
      mean    mean over bootstrap replicates
      ci_low, ci_high   percentile CI (95% by default)
      n_valid number of replicates that gave a non-NaN value
    """
    y_true, y_pred, blocks = np.asarray(y_true), np.asarray(y_pred), np.asarray(blocks)
    _, inv = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(inv == b) for b in range(inv.max() + 1)]
    n_blocks = len(members)

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        drawn = rng.choice(n_blocks, size=n_blocks, replace=True)
        idx = np.concatenate([members[b] for b in drawn])
        vals.append(metric(y_true[idx], y_pred[idx]))
    vals = np.asarray(vals, dtype=float)

    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {"point": metric(y_true, y_pred), "mean": np.nanmean(vals, axis=0),
            "ci_low": lo, "ci_high": hi, "n_valid": np.sum(~np.isnan(vals), axis=0)}


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def f1_vector(y_true, y_pred, n_classes, labels=None):
    """[macro-F1, F1 of class 0, ..., F1 of class K-1], fast (via bincount).

    Macro-F1 matches sklearn's f1_score(average="macro", zero_division=0): it averages
    over classes present in y_true or y_pred. Per-class F1 is NaN for a class with no
    true tiles (undefined, rather than a misleading 0); this only happens in resamples.
    If y_pred is 2-D (tiles x seeds), the vectors are averaged over seeds.

    labels: optional explicit class list (indices into 0..n_classes-1). Then the result is
    [macro-F1, F1 of labels[0], ..., F1 of labels[-1]], and macro-F1 is the mean over
    the listed classes that have true tiles (NaN-skip, as above). A prediction of a class
    outside the list is simply wrong: it lowers recall of the true class and adds no
    class to the average. Used for E2/E3 (7 PH classes scored from a 10-way model).
    """
    if y_pred.ndim == 2:
        return np.nanmean([f1_vector(y_true, y_pred[:, s], n_classes, labels)
                           for s in range(y_pred.shape[1])], axis=0)
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    n_true, n_pred = cm.sum(1), cm.sum(0)
    denom = n_true + n_pred
    f1 = np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)
    per_class = np.where(n_true > 0, f1, np.nan)
    if labels is not None:
        labels = np.asarray(labels)
        per_class = per_class[labels]
        macro = np.nanmean(per_class) if np.any(~np.isnan(per_class)) else np.nan
        return np.concatenate([[macro], per_class])
    macro = f1[denom > 0].mean()
    return np.concatenate([[macro], per_class])


def summarize_runs(pred_files, n_boot=2000):
    """Per-seed and across-seed tables from saved prediction files (.npz).

    Each file needs y_true, y_pred, classes, block, with tiles in the same order in
    every file. Returns (per_seed, summary) DataFrames.

    per_seed: one row per seed; macro-F1 with block-bootstrap CI (ci_low/ci_high) and the
      tile-level CI for comparison (tile_ci_low/tile_ci_high), then f1_<class>.
    summary: one row per metric (macro_f1, f1_<class>): mean and sd over seeds, and a 95%
      block-bootstrap CI of the seed-mean (each replicate resamples blocks once and
      averages the metric over all seeds), plus the tile-level CI of the same quantity.
    """
    import re
    import pandas as pd

    runs = []
    for f in pred_files:
        z = np.load(f)
        if "block" not in z.files:
            raise SystemExit(f"{f} has no `block` array; rerun train_baseline.py to regenerate it.")
        runs.append((int(re.search(r"seed(\d+)_", str(f)).group(1)), z))
    runs.sort(key=lambda r: r[0])

    classes = [str(c) for c in runs[0][1]["classes"]]
    y_true, blocks = runs[0][1]["y_true"], runs[0][1]["block"]
    for seed, z in runs[1:]:
        if not (np.array_equal(z["y_true"], y_true) and np.array_equal(z["block"], blocks)):
            raise SystemExit(f"seed {seed}: tile order differs from seed {runs[0][0]}")
    k = len(classes)
    metric = lambda yt, yp: f1_vector(yt, yp, k)
    cols = ["macro_f1"] + [f"f1_{c}" for c in classes]

    rows = []
    for seed, z in runs:
        y_pred = z["y_pred"]
        b = bootstrap_ci_blocks(y_true, y_pred, blocks, macro_f1_fast(k), n_boot=n_boot, seed=seed)
        _, tlo, thi = bootstrap_ci(y_true, y_pred, macro_f1_fast(k), n_boot=n_boot, seed=seed)
        row = {"seed": seed, "macro_f1": b["point"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
               "tile_ci_low": tlo, "tile_ci_high": thi}
        row.update(dict(zip(cols[1:], metric(y_true, y_pred)[1:])))
        rows.append(row)
    per_seed = pd.DataFrame(rows)

    stacked = np.stack([z["y_pred"] for _, z in runs], axis=1)  # tiles x seeds
    b = bootstrap_ci_blocks(y_true, stacked, blocks, metric, n_boot=n_boot, seed=0)
    _, tlo, thi = bootstrap_ci(y_true, stacked, metric, n_boot=n_boot, seed=0)
    summary = pd.DataFrame({
        "metric": cols,
        "mean": per_seed[cols].mean().values,
        "sd": per_seed[cols].std(ddof=1).values,
        "n_seeds": len(per_seed),
        "block_ci_low": b["ci_low"], "block_ci_high": b["ci_high"],
        "block_boot_n_valid": b["n_valid"],
        "tile_ci_low": tlo, "tile_ci_high": thi,
        "n_blocks": len(np.unique(blocks)), "n_tiles": len(y_true),
    })
    return per_seed, summary


def macro_f1_fast(n_classes):
    """Macro-F1 as a scalar metric, same value as macro_f1 but much faster."""
    return lambda yt, yp: f1_vector(yt, yp, n_classes)[0]


def per_class_recall(y_true, y_pred, class_names):
    r = recall_score(y_true, y_pred, labels=range(len(class_names)), average=None, zero_division=0)
    return dict(zip(class_names, np.round(r, 3)))


def report(y_true, y_pred, class_names):
    print(classification_report(y_true, y_pred, labels=range(len(class_names)),
                                target_names=class_names, zero_division=0))
    print(confusion_matrix(y_true, y_pred, labels=range(len(class_names))))
