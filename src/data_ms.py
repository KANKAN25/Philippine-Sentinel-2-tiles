"""EuroSAT multispectral (.tif) loading and normalisation for E4 (bands) and E5 (normalisation).

E1 trained on RGB PNGs made with a fixed 0-3000 stretch. Here the same tiles are read
from the original 13-band GeoTIFFs, so any band subset can be used, and the stretch is
applied the same way as in the PNG export (01_data_card.ipynb: to_uint8), so the RGB arm
reproduces E1's inputs.

Raw uint16 values are cached per split and band set; normalisation is applied after
loading, so E5 can compare stretch and standardisation on the same cached data.
"""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from bands import BAND_IDX

BAND_SETS = {
    "RGB": ["B04", "B03", "B02"],
    "RGB+NIR": ["B04", "B03", "B02", "B08"],
    "RGB+NIR+SWIR": ["B04", "B03", "B02", "B08", "B11", "B12"],
}
STRETCH_LO, STRETCH_HI = 0.0, 3000.0   # same fixed stretch as the E1 PNGs


def slug(band_set):
    return band_set.lower().replace("+", "")


def tif_path(ms_root, label, csv_path):
    """<ms_root>/<label>/<stem>.tif from a (Windows) path in splits.csv; works on any OS."""
    stem = Path(csv_path.split("\\")[-1]).stem
    return Path(ms_root) / label / f"{stem}.tif"


def read_tile(path, band_names):
    """One tile as (64, 64, C) uint16, bands in the order of band_names. rasterio is 1-based."""
    idx = [BAND_IDX[b] + 1 for b in band_names]
    with rasterio.open(path) as s:
        return np.moveaxis(s.read(idx), 0, -1)


def load_raw(df, split, band_set, ms_root, cache_dir):
    """Raw (N, 64, 64, C) uint16 of one split, rows in the order of splits.csv. Cached."""
    names = BAND_SETS[band_set]
    rows = df[df["split"] == split]
    paths = [tif_path(ms_root, l, p) for l, p in zip(rows["label"], rows["path"])]
    key = hashlib.sha256(("\n".join(p.parent.name + "/" + p.name for p in paths)
                          + "|" + ",".join(names)).encode()).hexdigest()
    cache = Path(cache_dir) / f"ms_{slug(band_set)}_{split}.npz"
    if cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                print(f"{split} [{band_set}]: loaded {len(z['x'])} tiles from cache")
                return z["x"]
        print(f"{split} [{band_set}]: cache is stale, rebuilding")

    missing = [p for p in paths if not p.exists()]
    if missing:
        ex = "\n  ".join(str(p) for p in missing[:5])
        raise SystemExit(f"{len(missing)} of {len(paths)} tiles are missing under {ms_root}. "
                         f"First few:\n  {ex}")
    x = np.empty((len(paths), 64, 64, len(names)), dtype=np.uint16)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, arr in enumerate(pool.map(lambda p: read_tile(p, names), paths)):
            x[i] = arr
            if (i + 1) % 4000 == 0 or i + 1 == len(paths):
                print(f"{split} [{band_set}]: read {i + 1}/{len(paths)}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=x, key=np.array(key))
    return x


def fixed_stretch(x, lo=STRETCH_LO, hi=STRETCH_HI):
    """clip((x - lo) / (hi - lo), 0, 1) * 255, truncated to uint8 as in the E1 PNG export.
    Returns float32 in 0-255 (the model rescales by 1/255 itself, as in E1)."""
    arr = x.astype("float32")
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype("uint8").astype("float32")


def fit_standardiser(x_train):
    """Per-band mean and std of the TRAIN tiles' raw values (no clipping). Fit on train only."""
    flat = x_train.reshape(-1, x_train.shape[-1]).astype("float64")
    return {"mean": flat.mean(0).tolist(), "std": flat.std(0).tolist()}


def standardise(x, stats):
    """(x - mean) / std per band, using stats from fit_standardiser (source train set).
    For target tiles use the SAME stats, so source and target share one scaling."""
    mean = np.asarray(stats["mean"], dtype="float32")
    std = np.asarray(stats["std"], dtype="float32")
    return (x.astype("float32") - mean) / std


def normalise(x, norm, stats=None):
    if norm == "stretch":
        return fixed_stretch(x)
    if norm == "standardise":
        return standardise(x, stats)
    raise ValueError(f"unknown norm {norm!r}")


def save_stats(stats, path):
    Path(path).write_text(json.dumps(stats, indent=2))
