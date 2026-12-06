import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bands import BAND_IDX
from data_ms import BAND_SETS, fixed_stretch, fit_standardiser, load_raw, read_tile, standardise, tif_path


def to_uint8_notebook(arr, lo=0.0, hi=3000.0):      # copy of 01_data_card.ipynb
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype("uint8")


def write_tile(path, tile_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.stack([np.full((64, 64), 1000 * j + tile_id, dtype="uint16") for j in range(13)])
    with rasterio.open(path, "w", driver="GTiff", height=64, width=64, count=13, dtype="uint16",
                       crs="EPSG:32635", transform=from_origin(0, 0, 10, 10)) as dst:
        dst.write(data)


def test_band_selection_order(tmp_path):
    write_tile(tmp_path / "Forest" / "Forest_7.tif", 7)
    x = read_tile(tmp_path / "Forest" / "Forest_7.tif", BAND_SETS["RGB+NIR+SWIR"])
    expected = [BAND_IDX[b] * 1000 + 7 for b in ["B04", "B03", "B02", "B08", "B11", "B12"]]
    assert x.shape == (64, 64, 6) and x[0, 0].tolist() == expected


def test_b8a_is_last_file_band(tmp_path):
    write_tile(tmp_path / "Forest" / "Forest_7.tif", 7)
    assert read_tile(tmp_path / "Forest" / "Forest_7.tif", ["B8A"])[0, 0, 0] == 12 * 1000 + 7


def test_stretch_matches_png_export():
    a = np.random.default_rng(0).integers(0, 30000, (5, 64, 64, 3)).astype("uint16")
    assert np.array_equal(fixed_stretch(a), to_uint8_notebook(a.astype("float32")).astype("float32"))


def test_standardise_uses_train_stats():
    tr = np.random.default_rng(1).integers(100, 3000, (20, 8, 8, 2)).astype("uint16")
    s = fit_standardiser(tr)
    z = standardise(tr, s)
    assert np.allclose(z.mean((0, 1, 2)), 0, atol=1e-3) and np.allclose(z.std((0, 1, 2)), 1, atol=1e-3)
    other = standardise(tr + 500, s)               # other data keeps the SAME scaling
    assert other.mean() > 0.5


def test_tif_path_from_windows_path():
    p = tif_path("/data/MS", "Forest", r"C:\Users\User\Downloads\EuroSAT_MS\Forest\Forest_7.tif")
    assert p == Path("/data/MS/Forest/Forest_7.tif")


def test_load_raw_order_and_cache(tmp_path):
    rows = []
    for i, label in enumerate(["Forest", "River", "Forest"]):
        write_tile(tmp_path / "ms" / label / f"{label}_{i}.tif", i)
        rows.append({"path": rf"C:\x\{label}\{label}_{i}.tif", "label": label, "block": f"b{i}", "split": "train"})
    df = pd.DataFrame(rows)
    x = load_raw(df, "train", "RGB", tmp_path / "ms", tmp_path / "cache")
    assert x.shape == (3, 64, 64, 3) and [int(v[0, 0, 0]) for v in x] == [3000, 3001, 3002]
    assert np.array_equal(x, load_raw(df, "train", "RGB", tmp_path / "ms", tmp_path / "cache"))
