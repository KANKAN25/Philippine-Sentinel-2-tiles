# E3 summary for the manuscript (for M5)

Owner: M2 (AIRA). Experiment E3: do ImageNet-pretrained backbones transfer better from EuroSAT to the Philippine tiles than the E1 small CNN? Everything below was run; nothing is planned-only.

## 1. One-paragraph answer
Fine-tuning ImageNet-pretrained backbones raised Philippine macro-F1 from 0.432 (E2, zero-shot E1 small CNN) to 0.514 (MobileNetV2) and 0.550 (ResNet50V2). Only ResNet50V2 fine-tuned is clearly above E2 (+0.118, 95% CI 0.067 to 0.162, paired t p = 0.002). Frozen backbones gave no reliable gain. All models score about 0.93 on EuroSAT, so the remaining Philippine gap (drop 0.38 to 0.42) is domain shift, not weak EuroSAT accuracy.

## 2. Final table (5 seeds; `results/tables/e3_main_table.csv`)

| Model | PH macro-F1 (mean ± SD) | 95% CI | EuroSAT val macro-F1 | Drop | Gain over E2 | CI of gain | paired t p |
|---|---|---|---|---|---|---|---|
| E2: E1 small CNN, zero-shot | 0.432 ± 0.056 | 0.395-0.464 | 0.926 | 0.494 | - | - | - |
| MobileNetV2 frozen | 0.477 ± 0.010 | 0.426-0.521 | 0.893 | 0.416 | +0.045 | -0.004 to 0.089 | 0.137 |
| MobileNetV2 fine-tuned | 0.514 ± 0.043 | 0.467-0.555 | 0.933 | 0.419 | +0.082 | 0.033 to 0.127 | 0.069 |
| ResNet50V2 frozen | 0.470 ± 0.008 | 0.418-0.519 | 0.887 | 0.417 | +0.038 | -0.014 to 0.088 | 0.158 |
| ResNet50V2 fine-tuned | 0.550 ± 0.020 | 0.499-0.592 | 0.933 | 0.383 | +0.118 | 0.067 to 0.162 | 0.002 |

"Drop" = EuroSAT val macro-F1 minus PH macro-F1. Wilcoxon p was 0.125 (frozen) and 0.0625 (fine-tuned); with 5 seeds the smallest possible two-sided value is 0.0625, so report the paired t-test and the bootstrap CI and mention this floor once.

## 3. What can and cannot be claimed
Can say:
- Pretraining plus fine-tuning improves PH macro-F1 over the zero-shot small CNN.
- ResNet50V2 fine-tuned is the best model and the only one reliably above E2.
- Fine-tuning beats freezing for both backbones.
- EuroSAT performance is near-identical (0.93) for both fine-tuned models, and a large PH gap remains.

Do not say:
- That ResNet50V2 is significantly better than MobileNetV2 (CIs overlap: 0.499-0.592 vs 0.467-0.555).
- That MobileNetV2 fine-tuned is significantly better than E2 (borderline: paired t p = 0.069; say "suggestive").
- That frozen backbones help.
- Anything about ConvNeXt-Tiny (not run).
- Per-class conclusions (not yet computed).

## 4. Methods (ready to adapt)
Two ImageNet-pretrained backbones, MobileNetV2 and ResNet50V2 (the Keras variant of ResNet50), were compared with the E1 small CNN baseline. Each backbone received a new 10-class head (dropout 0.2). Input was 64x64 RGB, rescaled to [-1, 1] inside the model. Training had two stages per seed: (1) frozen backbone, head only, Adam lr 1e-3, up to 10 epochs; (2) fine-tuning of the top 30 backbone layers (BatchNorm layers kept frozen), Adam lr 1e-4, up to 20 epochs. Batch size 64; early stopping on validation loss with patience 5 and best weights restored; seeds 1 to 5. E1 differs in that it is trained from scratch for up to 30 epochs at lr 1e-3; this budget and initialization difference should be stated. Early stopping was active in both stages, so training ended before the caps (frozen 9 to 10 epochs; fine-tune 8 to 14 for MobileNetV2 and 6 to 7 for ResNet50V2). Training ran on a Colab T4 GPU with Python 3.13, TensorFlow 2.21 and Keras 3.13 (recorded in `runs/e3_<backbone>_val_meta.json`; its `git_commit` field is null because Colab was not a git checkout, so cite the repo commit of the merged pull request).

Evaluation matches E2. The Philippine test set is the 508 tiles (249 blocks of 8x8 tiles) with `split_r1 == "test"` in `ph_tiles/ph_split.csv`, used once. Prediction is the argmax over the 10 EuroSAT classes; Pasture is mapped to HerbaceousVegetation and PermanentCrop to AnnualCrop; Highway is not mapped, so a Highway prediction counts as an error. The primary metric is macro-F1 over the 7 Philippine classes (AnnualCrop, Forest, HerbaceousVegetation, Industrial, Residential, River, SeaLake). The EuroSAT side uses the same mapping and the same 7 classes. Uncertainty is mean ± SD over 5 seeds plus 95% block-bootstrap CIs (blocks resampled, 2000 replicates); differences from E2 are paired by seed (paired t-test and exact Wilcoxon).

## 5. Results text (ready to adapt)
Frozen backbones gave small, statistically unreliable gains over E2 (MobileNetV2 +0.045, ResNet50V2 +0.038; both difference CIs include zero). Fine-tuning improved both models: MobileNetV2 reached 0.514 ± 0.043 (+0.082 over E2, CI 0.033 to 0.127, paired t p = 0.069) and ResNet50V2 reached 0.550 ± 0.020 (+0.118, CI 0.067 to 0.162, paired t p = 0.002). The two fine-tuned models had overlapping CIs, so we do not claim a difference between them. EuroSAT validation macro-F1 was 0.933 for both, close to the E1 value of 0.926, so the Philippine drop shrank (0.494 for E2 to 0.383 for ResNet50V2) but remained large.

## 6. Limitations to state
- 508 test tiles; River has only 37 labelled tiles overall, so class-level scores are noisy.
- Highway, Pasture and PermanentCrop have no Philippine labels; handled by the mapping in section 4.
- E1 and E3 differ in initialization (scratch vs ImageNet) and epoch budget.
- Philippine labels come from two annotators, one of them AI-assisted (see `AI_USE.md`); kappa 0.853 on real classes (515 tiles), 0.567 when "unsure" is counted as a label (901 tiles).
- Only two scenes (Cebu 2026-04-25, Luzon 2026-10-15).
- Per-class results are descriptive only (26 to 110 test tiles per class: River 26, AnnualCrop 50, Forest 56, Herbaceous 63, SeaLake 95, Residential 108, Industrial 110), with no significance tests.

## 6b. Per-class F1 on the Philippine test set (mean over 5 seeds; `results/tables/e3_per_class_f1.csv`, figure `results/figures/e3_per_class_f1.png`)

| Class | E2 small CNN | MobileNetV2 fine-tuned | ResNet50V2 fine-tuned |
|---|---|---|---|
| AnnualCrop | 0.454 | 0.524 | 0.382 |
| Forest | 0.526 | 0.452 | 0.410 |
| HerbaceousVegetation | 0.146 | 0.379 | 0.457 |
| Industrial | 0.772 | 0.744 | 0.771 |
| Residential | 0.727 | 0.630 | 0.747 |
| River | 0.139 | 0.544 | 0.552 |
| SeaLake | 0.260 | 0.326 | 0.530 |
| Macro | 0.432 | 0.514 | 0.550 |

Reading: Industrial and Residential are easy for every model. Pretraining mainly helps River, Herbaceous and (for ResNet50V2) SeaLake. AnnualCrop and Forest do not improve for ResNet50V2 (they drop). In the ResNet50V2 confusion matrix, Forest is often called Herbaceous (141 of 280 predictions), AnnualCrop is often called Pasture (106 of 250, counted as Herbaceous by the mapping), and SeaLake has precision 0.983 but recall 0.364. Training length: MobileNetV2 fine-tuning ran 8 to 14 epochs (mean 10.4) and ResNet50V2 fine-tuning 6 to 7 epochs, so early stopping ended training well before the 20-epoch cap; the frozen stage ran 9 to 10 epochs.

## 7. Where everything is (repo paths)
Code:
- `src/train_e3_transfer.py` (training), `src/e3_eval.py` (scoring and tables).

Results:
- `results/tables/e3_main_table.csv` (the table above) and `results/tables/e3_notes.md` (technical notes in E2 style).
- `results/tables/e3_<backbone>_<stage>_per_seed.csv` and `_summary.csv`, with per-region (CEB, CLZ) numbers.
- `results/preds/e3_<backbone>_<stage>_ph_seed<N>.npz` (Philippine predictions) and `..._seed<N>_val.npz` (EuroSAT).

Run logs:
- `runs/e3_<backbone>_seed<N>_<stage>.csv`: per-epoch training log for each seed and stage (frozen, finetune).
- `runs/e3_<backbone>_<split>_meta.json`: settings and git commit used for each run.

Not in the repo: the saved `.keras` model files (large). The Philippine tile set and docs are in `ph_tiles/` and `docs/ph_labelled/`.

## 8. How to reproduce
```
python src/train_e3_transfer.py --data data --backbone mobilenetv2 --ph-dir ph_tiles
python src/train_e3_transfer.py --data data --backbone resnet50v2  --ph-dir ph_tiles
python src/e3_eval.py
```
Requires the EuroSAT data in `data/`, `ph_tiles/ph_split.csv` (do not regenerate), and the E2 predictions in `results/preds/e2_ph_seed*.npz`. ImageNet weights download automatically (needs internet).
