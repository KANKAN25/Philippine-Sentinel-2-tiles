"""Toy checks for the bootstrap CIs.  Run:  python tests/test_evaluate.py  (or pytest)."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import bootstrap_ci, bootstrap_ci_blocks, f1_vector, macro_f1


def toy(n_blocks=20, per_block=50, seed=0):
    """Binary task where whole blocks are either all right or all wrong.

    Errors are perfectly correlated within a block, so tiles are not independent and
    the block bootstrap should give a much wider CI than the tile bootstrap.
    """
    rng = np.random.default_rng(seed)
    blocks = np.repeat([f"b{i}" for i in range(n_blocks)], per_block)
    y_true = rng.integers(0, 2, size=len(blocks))
    wrong_block = rng.random(n_blocks) < 0.3
    y_pred = np.where(np.repeat(wrong_block, per_block), 1 - y_true, y_true)
    return y_true, y_pred, blocks


def test_block_ci_contains_point_and_is_wider_than_tile_ci():
    y_true, y_pred, blocks = toy()
    r = bootstrap_ci_blocks(y_true, y_pred, blocks, macro_f1, n_boot=500, seed=0)
    point, tlo, thi = bootstrap_ci(y_true, y_pred, macro_f1, n_boot=500, seed=0)
    assert np.isclose(r["point"], point)
    assert r["ci_low"] <= r["point"] <= r["ci_high"]
    assert abs(r["mean"] - r["point"]) < 0.05
    assert r["n_valid"] == 500
    assert (r["ci_high"] - r["ci_low"]) > 3 * (thi - tlo)


def test_one_tile_per_block_equals_tile_bootstrap():
    # With every tile in its own block (blocks sorted like the tiles), both functions
    # draw the same indices from the same RNG, so the CIs must match exactly.
    rng = np.random.default_rng(1)
    y_true, y_pred = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    blocks = np.arange(200)
    r = bootstrap_ci_blocks(y_true, y_pred, blocks, macro_f1, n_boot=200, seed=7)
    _, lo, hi = bootstrap_ci(y_true, y_pred, macro_f1, n_boot=200, seed=7)
    assert np.isclose(r["ci_low"], lo) and np.isclose(r["ci_high"], hi)


def test_same_seed_same_result():
    y_true, y_pred, blocks = toy()
    a = bootstrap_ci_blocks(y_true, y_pred, blocks, macro_f1, n_boot=100, seed=3)
    b = bootstrap_ci_blocks(y_true, y_pred, blocks, macro_f1, n_boot=100, seed=3)
    assert a["ci_low"] == b["ci_low"] and a["ci_high"] == b["ci_high"]


def test_f1_vector_matches_sklearn():
    rng = np.random.default_rng(2)
    for _ in range(20):
        y_true, y_pred = rng.integers(0, 5, 100), rng.integers(0, 5, 100)
        y_pred[y_pred == 4] = 3  # class 4 never predicted
        v = f1_vector(y_true, y_pred, 5)
        assert np.isclose(v[0], macro_f1(y_true, y_pred))
        ref = f1_score(y_true, y_pred, labels=range(5), average=None, zero_division=0)
        assert np.allclose(v[1:], ref)


def test_class_absent_from_resample_is_nan_not_zero():
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 2])
    v = f1_vector(y_true[:4], y_pred[:4], 3)  # class 2 has no true tiles here
    assert np.isnan(v[3]) and not np.isnan(v[0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
