"""E6: few-shot adaptation of the E1 small CNN to the Philippine tiles.

For each seed s (1-5), the E1 model of seed s is fine-tuned on k PH tiles per class taken from
the adapt side of split_r1 (k = 5, 10, 25 and all 209), then scored on the 508 split_r1 test
tiles, the same test set as E2. k = 0 is E2 (zero-shot). Two modes: "full" (all layers, BN
frozen, lr 1e-4) and "head" (last Dense layer only, lr 1e-3). Samples are nested per seed.
Repeated splits: k = 10, "full", split r paired with seed r (r = 1..5), each scored on its own
test side against zero-shot on the same tiles.

Settings are fixed in E6_E7_hypotheses.md. Usage (from the repo root):
  python src/e6_fewshot.py
Writes results/preds/e6_*.npz, results/tables/e6_*.csv, results/figures/e6_*.
"""
import argparse, json, platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fewshot import (CLASSES, PH_CLASSES, COLS, STEPS, BATCH, LR, f1v, load_split,
                     nested_sample, take, fine_tune, predict, boot_reps, ci)

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="models")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--ks", default="5,10,25,all")
ap.add_argument("--modes", nargs="+", default=["full", "head"])
ap.add_argument("--n-boot", type=int, default=2000)
a = ap.parse_args()
KS = [None if k == "all" else int(k) for k in a.ks.split(",")]
kname = lambda k: "all" if k is None else str(k)

PREDS, TABLES, FIGS = Path("results/preds"), Path("results/tables"), Path("results/figures")
for p in (PREDS, TABLES, FIGS):
    p.mkdir(parents=True, exist_ok=True)

df, X, Y = load_split()
test = np.flatnonzero(df["split_r1"] == "test")
adapt = np.flatnonzero(df["split_r1"] == "adapt")
y_te, blocks = Y[test], df["block"].to_numpy()[test]
mpath = lambda s: Path(a.models) / f"e1_smallcnn_rgb_seed{s}.keras"


def run(name, s, train_idx, mode, test_idx):
    """Fine-tune (or load saved predictions) and return the raw argmax on test_idx."""
    out = PREDS / f"{name}.npz"
    if out.exists():
        z = np.load(out)
        assert list(z["tile_file"]) == list(df["tile_file"].iloc[test_idx]), out
        return z["y_pred"]
    model = fine_tune(mpath(s), X[train_idx], Y[train_idx], mode, seed=s)
    probs = predict(model, X[test_idx])
    np.savez(out, y_true=Y[test_idx], y_pred=probs.argmax(1), probs=probs, classes=np.array(CLASSES),
             tile_file=df["tile_file"].iloc[test_idx].to_numpy(str),
             block=df["block"].iloc[test_idx].to_numpy(str),
             region=df["region"].iloc[test_idx].to_numpy(str),
             train_tiles=df["tile_file"].iloc[train_idx].to_numpy(str))
    print(f"{name}: trained on {len(train_idx)} tiles, test macro-F1 {f1v(Y[test_idx], probs.argmax(1))[0]:.3f}")
    return probs.argmax(1)


# ---- zero-shot (k = 0) = E2 predictions ---------------------------------------------------
pred = {}                                   # (mode, k) -> tiles x seeds raw argmax
zs = []
for s in a.seeds:
    z = np.load(PREDS / f"e2_ph_seed{s}.npz")
    assert list(z["tile_file"]) == list(df["tile_file"].iloc[test])
    zs.append(z["y_pred"])
pred[("zero-shot", 0)] = np.stack(zs, 1)

# ---- main runs ----------------------------------------------------------------------------
n_train = {}
for s in a.seeds:
    order = nested_sample(df, adapt, seed=s)
    for k in KS:
        idx = take(order, k)
        n_train[kname(k)] = len(idx)
        for mode in a.modes:
            pred.setdefault((mode, kname(k)), [None] * len(a.seeds))
            pred[(mode, kname(k))][a.seeds.index(s)] = run(f"e6_{mode}_k{kname(k)}_seed{s}", s, idx, mode, test)
for key in list(pred):
    if key[0] != "zero-shot":
        pred[key] = np.stack(pred[key], 1)

# ---- per seed table -----------------------------------------------------------------------
rows = []
for (mode, k), stack in pred.items():
    for j, s in enumerate(a.seeds):
        v = f1v(y_te, stack[:, j])
        row = {"mode": mode, "k": k, "n_train": 0 if mode == "zero-shot" else n_train[k], "seed": s}
        row.update(dict(zip(COLS, v)))
        for r in ("CEB", "CLZ"):
            m = df["region"].to_numpy()[test] == r
            row[f"macro_f1_{r}"] = f1v(y_te[m], stack[m, j])[0]
        rows.append(row)
per_seed = pd.DataFrame(rows)
per_seed.to_csv(TABLES / "e6_per_seed.csv", index=False)

# ---- summary with paired block bootstrap ----------------------------------------------
arms = {f"{m}|{k}": st for (m, k), st in pred.items()}
R = boot_reps(y_te, arms, blocks, n_boot=a.n_boot, seed=0)
zkey = "zero-shot|0"
summ = []
for key in arms:
    mode, k = key.split("|")
    ps = per_seed[(per_seed["mode"] == mode) & (per_seed["k"].astype(str) == k)]
    lo, hi = ci(R[key])
    row = {"mode": mode, "k": k, "n_train": int(ps["n_train"].iloc[0]),
           "macro_f1_mean": ps["macro_f1"].mean(), "macro_f1_sd": ps["macro_f1"].std(ddof=1),
           "ci_low": lo[0], "ci_high": hi[0]}
    for c in PH_CLASSES:
        row[f"f1_{c}"] = ps[f"f1_{c}"].mean()
    if key != zkey:
        z = per_seed[per_seed["mode"] == "zero-shot"].sort_values("seed")["macro_f1"].to_numpy()
        v = ps.sort_values("seed")["macro_f1"].to_numpy()
        d = v - z
        dlo, dhi = ci(R[key] - R[zkey])
        t = stats.ttest_rel(v, z)
        supported = (dlo[0] > 0 or dhi[0] < 0) and abs(d.mean()) > max(v.std(ddof=1), z.std(ddof=1))
        row.update({"gain_vs_zero_shot": d.mean(), "gain_ci_low": dlo[0], "gain_ci_high": dhi[0],
                    "paired_t_p": t.pvalue, "supported": supported})
    summ.append(row)
summary = pd.DataFrame(summ)

# full vs head at each k (paired)
fvh = []
for k in [kname(k) for k in KS]:
    if f"full|{k}" in R and f"head|{k}" in R:
        f = per_seed[(per_seed["mode"] == "full") & (per_seed["k"] == k)].sort_values("seed")["macro_f1"].to_numpy()
        h = per_seed[(per_seed["mode"] == "head") & (per_seed["k"] == k)].sort_values("seed")["macro_f1"].to_numpy()
        dlo, dhi = ci(R[f"full|{k}"] - R[f"head|{k}"])
        fvh.append({"k": k, "full_minus_head": (f - h).mean(), "ci_low": dlo[0], "ci_high": dhi[0],
                    "paired_t_p": stats.ttest_rel(f, h).pvalue,
                    "supported": (dlo[0] > 0 or dhi[0] < 0) and abs((f - h).mean()) > max(f.std(ddof=1), h.std(ddof=1))})
pd.DataFrame(fvh).to_csv(TABLES / "e6_full_vs_head.csv", index=False)

# step from one k to the next, per mode (paired)
steps = []
kk = ["0"] + [kname(k) for k in KS]
for mode in a.modes:
    for k0, k1 in zip(kk[:-1], kk[1:]):
        a0 = zkey if k0 == "0" else f"{mode}|{k0}"
        g = lambda k: per_seed[(per_seed["mode"] == ("zero-shot" if k == "0" else mode)) &
                               (per_seed["k"].astype(str) == k)].sort_values("seed")["macro_f1"].to_numpy()
        v0, v1 = g(k0), g(k1)
        dlo, dhi = ci(R[f"{mode}|{k1}"] - R[a0])
        steps.append({"mode": mode, "from_k": k0, "to_k": k1, "diff": (v1 - v0).mean(), "ci_low": dlo[0],
                      "ci_high": dhi[0], "paired_t_p": stats.ttest_rel(v1, v0).pvalue,
                      "supported": (dlo[0] > 0 or dhi[0] < 0) and abs((v1 - v0).mean()) > max(v0.std(ddof=1), v1.std(ddof=1))})
steps = pd.DataFrame(steps)
steps.to_csv(TABLES / "e6_k_steps.csv", index=False)

# per-class gain CIs for "full" (descriptive)
pc = []
for k in [kname(k) for k in KS]:
    key = f"full|{k}"
    lo, hi = ci(R[key] - R[zkey])
    for j, c in enumerate(PH_CLASSES, start=1):
        pc.append({"k": k, "class": c, "zero_shot_f1": summary.loc[summary["mode"] == "zero-shot", f"f1_{c}"].iloc[0],
                   "f1": summary.loc[(summary["mode"] == "full") & (summary["k"] == k), f"f1_{c}"].iloc[0],
                   "gain_ci_low": lo[j], "gain_ci_high": hi[j]})
pc = pd.DataFrame(pc)
pc["gain"] = pc["f1"] - pc["zero_shot_f1"]
pc.to_csv(TABLES / "e6_per_class_full.csv", index=False)

order_k = {"0": 0, "5": 1, "10": 2, "25": 3, "all": 4}
summary = summary.sort_values(["mode", "k"], key=lambda c: c.map(order_k) if c.name == "k" else c)
summary.to_csv(TABLES / "e6_summary.csv", index=False)

# ---- repeated splits, k = 10, full ----------------------------------------------------------
rep = []
for r in range(1, 6):
    s = r
    te_r = np.flatnonzero(df[f"split_r{r}"] == "test")
    ad_r = np.flatnonzero(df[f"split_r{r}"] == "adapt")
    idx = take(nested_sample(df, ad_r, seed=s), 10)
    if r == 1:
        ft = pred[("full", "10")][:, a.seeds.index(s)]
    else:
        ft = run(f"e6_rep_r{r}_full_k10_seed{s}", s, idx, "full", te_r)
    out0 = PREDS / f"e6_rep_r{r}_zeroshot_seed{s}.npz"
    if out0.exists():
        zp = np.load(out0)["y_pred"]
    else:
        import keras
        probs = predict(keras.models.load_model(mpath(s)), X[te_r])
        zp = probs.argmax(1)
        np.savez(out0, y_true=Y[te_r], y_pred=zp, probs=probs, tile_file=df["tile_file"].iloc[te_r].to_numpy(str))
    f_ft, f_zs = f1v(Y[te_r], ft)[0], f1v(Y[te_r], zp)[0]
    rep.append({"split": f"r{r}", "seed": s, "n_test": len(te_r), "n_train": len(idx),
                "zero_shot_macro_f1": f_zs, "full_k10_macro_f1": f_ft, "gain": f_ft - f_zs})
rep = pd.DataFrame(rep)
rep.to_csv(TABLES / "e6_repeated_splits.csv", index=False)

Path("runs/e6_meta.json").write_text(json.dumps({
    "seeds": a.seeds, "ks": [kname(k) for k in KS], "n_train": n_train, "modes": a.modes,
    "steps": STEPS, "batch": BATCH, "lr": LR, "bn": "frozen (inference mode)",
    "augment": "random horizontal flip + random 90-degree rotation",
    "sampling": "class-balanced, with replacement", "split": "split_r1",
    "n_test": int(len(test)), "n_boot": a.n_boot, "python": platform.python_version(),
    "tensorflow": __import__("tensorflow").__version__, "keras": __import__("keras").__version__}, indent=2))

# ---- figures ------------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

# 1. macro-F1 vs k
xs = ["0", "5", "10", "25", "all"]
xpos = np.arange(len(xs))
fig, ax = plt.subplots(figsize=(6.0, 3.8))
zrow = summary[summary["mode"] == "zero-shot"].iloc[0]
for mode, col, lab, off in (("full", BLUE, "fine-tune all layers", -0.06), ("head", ORANGE, "fine-tune last layer", 0.06)):
    S = summary[summary["mode"] == mode].set_index("k")
    m = [zrow["macro_f1_mean"]] + [S.loc[k, "macro_f1_mean"] for k in xs[1:]]
    lo = [zrow["ci_low"]] + [S.loc[k, "ci_low"] for k in xs[1:]]
    hi = [zrow["ci_high"]] + [S.loc[k, "ci_high"] for k in xs[1:]]
    ax.plot(xpos + off, m, "-o", color=col, ms=4, label=lab, zorder=3)
    ax.errorbar(xpos + off, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="none", ecolor=col,
                elinewidth=0.9, capsize=2, zorder=2)
    for i, k in enumerate(xs):
        v = per_seed[(per_seed["mode"] == ("zero-shot" if k == "0" else mode)) & (per_seed["k"].astype(str) == k)]["macro_f1"]
        ax.scatter(np.full(len(v), xpos[i] + off), v, s=6, color=INK, zorder=4)
ax.set_xticks(xpos, ["0\n(zero-shot, E2)", "5", "10", "25*", f"all\n({n_train['all']} tiles)"])
ax.set_xlabel("PH adaptation tiles per class (k)")
ax.set_ylabel("PH test macro-F1 (7 classes)")
ax.set_ylim(0, 1)
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.set_title("E6: few-shot adaptation of the E1 small CNN\nmean of 5 seeds; bars: 95% block-bootstrap CI; dots: seeds",
             fontsize=9, loc="left")
ax.text(0, -0.30, "*k = 25 uses all 19 AnnualCrop and 11 River adapt tiles", transform=ax.transAxes, fontsize=7, color=INK2)
fig.tight_layout()
fig.savefig(FIGS / "e6_macro_f1_vs_k.png", dpi=200)
plt.close(fig)
summary.to_csv(FIGS / "e6_macro_f1_vs_k.csv", index=False)

# 2. per-class F1 heatmap, full mode
mat = np.array([[summary[(summary["mode"] == ("zero-shot" if k == "0" else "full")) & (summary["k"].astype(str) == k)][f"f1_{c}"].iloc[0]
                 for k in xs] for c in PH_CLASSES])
fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if mat[i, j] > 0.6 else INK)
ntest = [int((y_te == CLASSES.index(c)).sum()) for c in PH_CLASSES]
ax.set_yticks(range(len(PH_CLASSES)), [f"{c} (n={n})" for c, n in zip(PH_CLASSES, ntest)])
ax.set_xticks(range(len(xs)), ["0 (E2)", "5", "10", "25", "all"])
ax.set_xlabel("PH adaptation tiles per class (k), fine-tune all layers")
ax.spines[:].set_visible(False)
ax.set_title("E6: per-class F1 on the PH test tiles (mean of 5 seeds)", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(FIGS / "e6_per_class_f1.png", dpi=200)
plt.close(fig)
pd.DataFrame(mat, index=PH_CLASSES, columns=xs).to_csv(FIGS / "e6_per_class_f1.csv")

# ---- printout -----------------------------------------------------------------------------
pd.set_option("display.width", 200)
print(summary[["mode", "k", "n_train", "macro_f1_mean", "macro_f1_sd", "ci_low", "ci_high",
               "gain_vs_zero_shot", "gain_ci_low", "gain_ci_high", "paired_t_p", "supported"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nfull vs head:\n" + pd.DataFrame(fvh).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nk steps:\n" + steps.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nrepeated splits (k=10, full):\n" + rep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"gain over repeats: {rep['gain'].mean():.3f} ± {rep['gain'].std(ddof=1):.3f}")
