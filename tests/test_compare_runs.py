import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare_runs import compare


def fake(y, blocks, acc, seed, k=3):
    rng = np.random.default_rng(seed)
    pred = np.where(rng.random(len(y)) < acc, y, rng.integers(0, k, len(y)))
    return {"y_true": y, "y_pred": pred, "block": blocks, "classes": np.array(["a", "b", "c"])}


def test_clear_difference_is_detected_and_identical_is_not():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    blocks = np.repeat(np.arange(60), 10).astype(str)
    hi = [fake(y, blocks, 0.9, s) for s in range(3)]
    lo = [fake(y, blocks, 0.6, 10 + s) for s in range(3)]
    out, _, _ = compare(hi, lo, n_boot=300)
    assert out.loc[0, "diff_A_minus_B"] > 0.1 and out.loc[0, "excludes_zero"]
    same, _, _ = compare(hi, hi, n_boot=300)
    assert same.loc[0, "diff_A_minus_B"] == 0 and not same.loc[0, "excludes_zero"]
