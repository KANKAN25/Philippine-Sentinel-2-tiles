# E2 notes: zero-shot transfer of the E1 RGB SmallCNN to the Philippine test tiles

Script: `src/e2_ph_eval.py` (run from the repo root). Models: `models/e1_smallcnn_rgb_seed{1..5}.keras`, unchanged.

## Test set
- `ph_tiles/ph_split.csv` from `src/g4_ph_split.py` with default arguments (block 8x8 tiles = 512 px, adapt-frac 0.3, 5 repeats, 3000 tries, seed 0). Generated once on 2026-12-07; do not regenerate.
- E2 uses only rows with `split_r1 == "test"`: 508 tiles in 249 blocks. Adapt tiles are never read.
- Input: RGB PNG read as float32 in 0-255, with no other preprocessing (the model rescales inside, as in E1).

## Metric (the same for E3)
1. Prediction = argmax over the 10 EuroSAT classes.
2. Mapping: Pasture -> HerbaceousVegetation, PermanentCrop -> AnnualCrop. Highway is not mapped. A Highway prediction is wrong: it lowers the recall of the true class and adds Highway to no average.
3. **Primary metric: macro-F1 over the 7 PH classes** (AnnualCrop, Forest, HerbaceousVegetation, Industrial, Residential, River, SeaLake). It uses the explicit class list `f1_vector(y_true, y_pred, 10, labels=LABELS)` in `src/evaluate.py`, which matches `sklearn f1_score(labels=LABELS, average="macro", zero_division=0)` on the full set.
4. Source side: the E1 EuroSAT val predictions (`results/preds/e1_smallcnn_rgb_seed*_val.npz`) with the same mapping on y_true and y_pred, scored over the same 7 classes. Highway-true val tiles are kept: their predictions as one of the 7 classes count as false positives. Sensitivity check with those tiles dropped: source macro-F1 0.933 ± 0.019, against 0.926 ± 0.024 in the main result.
5. **Drop** = source macro-F1 − PH macro-F1, per seed (paired by seed).

## Uncertainty
- mean ± SD: over the 5 seeds (ddof = 1).
- 95% CI: block bootstrap of the **seed-mean** metric, with 2000 replicates. Each replicate resamples whole blocks with replacement once and averages the metric over all 5 seeds. PH blocks come from the `block` column of `ph_split.csv`; EuroSAT val blocks come from E1. The CI of the drop resamples source and PH blocks independently within each replicate. Seed variance is not in this CI; it is in the SD.
- In a resample where a class has no true tiles, that class's F1 is NaN and is left out of the macro average for that replicate. On the full sets all 7 classes are present. `block_boot_n_valid` counts the replicates that gave a value.
- Paired t-test (`scipy.stats.ttest_rel`) and Wilcoxon signed-rank test (`scipy.stats.wilcoxon`, exact) on the 5 per-seed drops. With n = 5 the smallest possible two-sided Wilcoxon p is 0.0625, so it cannot fall below 0.05.
- CEB/CLZ: the same metric on each region's test tiles. CEB has only 4 River test tiles, so the CEB River F1 is very noisy.

## Files
- `results/preds/e2_ph_seed*.npz`: y_true (10-class index), y_pred (raw argmax), y_pred_mapped, probs, classes, ph_classes, tile_file, path, region, block.
- `results/tables/e2_per_seed.csv`, `results/tables/e2_summary.csv`.
- `results/figures/e2_per_class_f1.*`, `e2_drop.*`, `e2_ph_confusion.*` (7 true x 10 predicted, raw predictions before mapping, summed over seeds), `e2_ceb_sealake_grid.*` (16 random CEB SeaLake test tiles, rng seed 0, captioned with the majority raw prediction).
