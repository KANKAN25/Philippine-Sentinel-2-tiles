# E8 and Grad-CAM: hypotheses and decision rule

Owner: M5 (Rabe). Written before running E8 (label audit) and Grad-CAM error analysis on the locked Philippine test tiles.
Already seen: E2 zero-shot PH macro-F1 `0.432 ± 0.056` (E1 small CNN, 5 seeds), E3 ResNet50V2 fine-tuned `0.550 ± 0.020`, E5 histogram-matched RGB `0.533 ± 0.036`.

## Setup fixed in advance

- Test set: `ph_tiles/ph_split.csv` rows with `split_r1 == "test"` (508 tiles across 249 spatial blocks), joined to `ph_tiles/labels_all.csv` (`person1`, `claude`, `final`, `resolution`, `group`).
- Models audited for E8 (no retraining):
  - E2 zero-shot small CNN (`results/preds/e2_ph_seed{1..5}.npz`)
  - E3 fine-tuned ResNet50V2 (`results/preds/e3_resnet50v2_finetune_ph_seed{1..5}.npz`)
  - E5 histogram-matched RGB small CNN (`results/preds/e5_ph_hist_seed{1..5}.npz`)
- Scoring matches E2: 10-way argmax with `Pasture -> HerbaceousVegetation`, `PermanentCrop -> AnnualCrop`, and `Highway` unmapped (wrong); 7-class macro-F1 and tile accuracy evaluated over 5 seeds.
- Grad-CAM: computed on the five saved E1 small CNN models (`models/e1_smallcnn_rgb_seed{1..5}.keras`) from the final ReLU activation layer before `GlobalAveragePooling2D`.

## Pre-stated hypotheses

H1. Across E2, E3 (ResNet50V2 fine-tuned) and E5 (histogram matching), accuracy and macro-F1 are higher on verbatim-agreed test tiles (`resolution == "agree"`) than on disagreed/rule-resolved test tiles (`resolution != "agree"`), because disagreed tiles reflect ambiguous or mixed scenes.
H2. Restricting E2 strictly to verbatim-agreed test tiles still leaves a large transfer drop relative to EuroSAT validation (`0.926`), showing that the ~0.49 transfer gap is primarily domain shift rather than annotation noise.
H3. On E2 misclassifications, only a minority of predictions match the ESA WorldCover sampling hint (`group`) or the non-final annotator's original label, confirming that most target errors are not simple manual-versus-map label disagreements.
H4. In Grad-CAM on E2 failures, misclassified `SeaLake` tiles show spatially diffuse activation across uniform water or coastal pond textures (consistent with E5's global blue-channel shift), whereas built-up predictions focus on high-contrast roof/road structures.

## Decision rule (same as E4–E7)

A difference between subsets or arms counts as supported only if (a) its 95% paired block-bootstrap interval (2,000 replicates resampling whole spatial blocks) excludes zero AND (b) its magnitude exceeds the larger seed SD of the two compared sides. Otherwise we report "no difference shown". Paired t-tests across the 5 seeds are reported alongside. Per-class and per-resolution breakdowns are descriptive.
