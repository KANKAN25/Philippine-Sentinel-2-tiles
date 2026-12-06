"""Paired comparison of two sets of runs (e.g. E4 RGB+NIR vs E4 RGB, or E5 standardise vs stretch).

Usage (from the repo root):
  python src/compare_runs.py --a "results/preds/e45_rgbnir_stretch_seed*_val.npz" \
                             --b "results/preds/e45_rgb_stretch_seed*_val.npz"
Prints A - B for macro-F1 and each class F1. A and B must cover the same tiles in the
same order (same split). Each bootstrap replicate resamples spatial blocks once and uses
that same resample for A and B (paired), averaging the metric over each side's seeds.

Reading the result: the difference is treated as real only if the 95% interval excludes
zero AND the difference is larger than the spread between seeds (sd of the per-seed
macro-F1 of the weaker-or-equal side, reported below).
"""
import argparse, glob
import numpy as np
import pandas as pd

from evaluate import bootstrap_ci_blocks, f1_vector


def load(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files match {pattern}")
    zs = [np.load(f) for f in files]
    return files, zs


def compare(zs_a, zs_b, n_boot=2000, seed=0):
    ref = zs_a[0]
    for z in zs_a + zs_b:
        if not (np.array_equal(z["y_true"], ref["y_true"]) and np.array_equal(z["block"], ref["block"])):
            raise SystemExit("runs do not cover the same tiles in the same order")
    classes = [str(c) for c in ref["classes"]]
    k = len(classes)
    pa = np.stack([z["y_pred"] for z in zs_a], axis=1)
    pb = np.stack([z["y_pred"] for z in zs_b], axis=1)
    na = pa.shape[1]
    joint = np.concatenate([pa, pb], axis=1)
    metric = lambda yt, yp: f1_vector(yt, yp[:, :na], k) - f1_vector(yt, yp[:, na:], k)
    r = bootstrap_ci_blocks(ref["y_true"], joint, ref["block"], metric, n_boot=n_boot, seed=seed)
    out = pd.DataFrame({"metric": ["macro_f1"] + [f"f1_{c}" for c in classes],
                        "diff_A_minus_B": r["point"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
    out["excludes_zero"] = (out.ci_low > 0) | (out.ci_high < 0)

    def seed_mf1(zs):
        return np.array([f1_vector(z["y_true"], z["y_pred"], k)[0] for z in zs])
    return out, seed_mf1(zs_a), seed_mf1(zs_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="optional CSV path")
    args = ap.parse_args()
    fa, za = load(args.a)
    fb, zb = load(args.b)
    out, ma, mb = compare(za, zb, args.n_boot)
    print(f"A: {len(fa)} seeds, macro-F1 {ma.mean():.3f} (sd {ma.std(ddof=1) if len(ma) > 1 else float('nan'):.3f})")
    print(f"B: {len(fb)} seeds, macro-F1 {mb.mean():.3f} (sd {mb.std(ddof=1) if len(mb) > 1 else float('nan'):.3f})")
    spread = max(ma.std(ddof=1) if len(ma) > 1 else 0, mb.std(ddof=1) if len(mb) > 1 else 0)
    d = out.loc[0]
    real = bool(d.excludes_zero) and abs(d.diff_A_minus_B) > spread
    print(f"macro-F1 A-B = {d.diff_A_minus_B:+.3f} [95% block CI {d.ci_low:+.3f}, {d.ci_high:+.3f}]; "
          f"larger seed sd = {spread:.3f} -> {'real difference' if real else 'not shown to be real'}")
    print(out.round(3).to_string(index=False))
    if args.out:
        out.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
