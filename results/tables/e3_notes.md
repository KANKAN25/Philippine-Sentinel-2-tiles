# E3 notes: ImageNet-pretrained MobileNetV2 and ResNet50V2 on EuroSAT, scored on the Philippine test tiles

Scripts: `src/train_e3_transfer.py` (training) and `src/e3_eval.py` (scoring). Run from the repo root, on a Colab T4 GPU.

```
python src/train_e3_transfer.py --data data --backbone mobilenetv2 --ph-dir ph_tiles
python src/train_e3_transfer.py --data data --backbone resnet50v2  --ph-dir ph_tiles
python src/e3_eval.py
```

## Models and training
- Backbones: MobileNetV2 and ResNet50V2 (the Keras variant of ResNet50), ImageNet weights, new 10-class head (dropout 0.2). Input 64x64 RGB, rescaled to [-1, 1] inside the model. ConvNeXt-Tiny was not run.
- Two stages per seed:
  1. Frozen: backbone fixed, head only. Adam lr 1e-3, up to 10 epochs.
  2. Fine-tune: top 30 backbone layers unfrozen (BatchNorm layers stay frozen). Adam lr 1e-4, up to 20 epochs.
- Batch 64. EarlyStopping on val_loss, patience 5, restore best weights. Seeds 1-5.
- Early stopping is active in both stages (EuroSAT val loss, patience 5, best weights restored), so the frozen stage can stop before its 10-epoch cap. Epochs actually run (from `runs/e3_*_seed*_*.csv`): MobileNetV2 frozen 10; MobileNetV2 fine-tune 8 to 14 (mean 10.4); ResNet50V2 frozen 9 to 10 (mean 9.8); ResNet50V2 fine-tune 6 to 7 (mean 6.2). These counts include the 5 patience epochs after the best epoch.
- Software and settings record: `runs/e3_mobilenetv2_val_meta.json` and `runs/e3_resnet50v2_val_meta.json` (Python 3.13.16, TensorFlow 2.21.0, Keras 3.13.2, Colab T4). `git_commit` is `null` in both because the Colab copy was not a git checkout; cite the repo commit of the merged pull request for the code version instead.
- Differences from E1: E1 is a small CNN trained from scratch with up to 30 epochs and lr 1e-3. E3 uses pretrained weights and 10 + 20 epoch caps. The EuroSAT split and the 10 classes are the same.

## Test set and metric (same as E2)
- Philippine test set: rows of `ph_tiles/ph_split.csv` with `split_r1 == "test"` (508 tiles, 249 blocks). Used once; adapt tiles are never read.
- Prediction = argmax over the 10 EuroSAT classes. Mapping: Pasture -> HerbaceousVegetation, PermanentCrop -> AnnualCrop. Highway is not mapped, so a Highway prediction is wrong.
- Primary metric: macro-F1 over the 7 PH classes (`f1_vector(..., labels=LABELS)`). Source side: EuroSAT val with the same mapping.
- Uncertainty: mean ± SD over 5 seeds; 95% CI by block bootstrap of the seed-mean metric. E3 - E2 difference: paired by seed, paired t-test and exact Wilcoxon. With n = 5 the smallest possible two-sided Wilcoxon p is 0.0625, so it cannot fall below 0.05.

## Results (5 seeds, `results/tables/e3_main_table.csv`)

| Model | PH macro-F1 (mean ± SD) | 95% CI | EuroSAT val | Drop | E3 - E2 | 95% CI of diff | paired t p |
|---|---|---|---|---|---|---|---|
| E2: E1 small CNN, zero-shot | 0.432 ± 0.056 | 0.395-0.464 | 0.926 | 0.494 | - | - | - |
| MobileNetV2 frozen | 0.477 ± 0.010 | 0.426-0.521 | 0.893 | 0.416 | +0.045 | -0.004 to 0.089 | 0.137 |
| MobileNetV2 fine-tuned | 0.514 ± 0.043 | 0.467-0.555 | 0.933 | 0.419 | +0.082 | 0.033 to 0.127 | 0.069 |
| ResNet50V2 frozen | 0.470 ± 0.008 | 0.418-0.519 | 0.887 | 0.417 | +0.038 | -0.014 to 0.088 | 0.158 |
| ResNet50V2 fine-tuned | 0.550 ± 0.020 | 0.499-0.592 | 0.933 | 0.383 | +0.118 | 0.067 to 0.162 | 0.002 |

## Reading
- Frozen backbones show no reliable gain over E2: the difference CIs include zero.
- Fine-tuning helps more than freezing. ResNet50V2 fine-tuned is the only result clearly above E2 (+0.118, CI excludes zero, paired t p = 0.002). MobileNetV2 fine-tuned is borderline (CI excludes zero, paired t p = 0.069).
- ResNet50V2 vs MobileNetV2 fine-tuned: the CIs overlap, so no claim that one is better.
- EuroSAT val is about 0.93 for both fine-tuned models, so the remaining Philippine gap (drop 0.38-0.42) is domain shift, not a lack of EuroSAT accuracy.

## Limitations
- 508 test tiles; River has few tiles overall (37), so class-level numbers are noisy.
- Highway, Pasture and PermanentCrop have no PH labels; handled by the mapping above.
- E1 and E3 differ in initialization and epoch budget (see above).
- Per-class F1 is in `results/tables/e3_per_class_f1.csv` and `results/figures/e3_per_class_f1.png`; the summed raw confusion matrix for ResNet50V2 fine-tuned is `results/tables/e3_resnet50v2_finetune_confusion_raw.csv`. Per-class scores are descriptive (26 to 110 test tiles per class, no tests).

## Files
- `results/tables/e3_main_table.csv`, `e3_<backbone>_<stage>_{per_seed,summary}.csv`.
- `results/preds/e3_<backbone>_<stage>_ph_seed<N>.npz` (y_true, y_pred, y_pred_mapped, probs, classes, ph_classes, tile_file, path, region, block) and `..._seed<N>_val.npz`.
- `runs/e3_<backbone>_seed<N>_<stage>.csv` (training logs), `runs/e3_<backbone>_<split>_meta.json`.
- Saved models (`models/e3_*_finetune_seed*.keras`) are not committed.
