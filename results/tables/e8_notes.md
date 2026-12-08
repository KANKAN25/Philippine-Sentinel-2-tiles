# E8 notes: label audit and Grad-CAM error analysis on the Philippine test tiles

Scripts: `src/e8_label_audit.py` and `src/e8_gradcam.py` (run from the repo root). Hypotheses and decision rule fixed prior to running in `docs/hypotheses/E8_hypotheses.md`.

```
python src/e8_label_audit.py
python src/e8_gradcam.py
```

## Setup
- Locked test set: `ph_tiles/ph_split.csv` rows with `split_r1 == "test"` (508 tiles across 249 spatial blocks), joined one-to-one with `ph_tiles/labels_all.csv` (`group`, `person1`, `claude`, `final`, `resolution`):
  - **Verbatim agreed (`resolution == "agree"`)**: 282 tiles (55.5%).
  - **Disagreed / rule-resolved (`resolution != "agree"`)**: 226 tiles (44.5%), including 114 one-annotator-unsure tiles (`accepted_person1` 85, `accepted_claude` 29), 63 `industrial_rule`, 14 `rechecked`, and 35 real-class conflicts (`conflict_old_review` 24, `conflict_claude` 11).
- Audited 5-seed prediction arms (no retraining):
  - E2 zero-shot small CNN (`results/preds/e2_ph_seed{1..5}.npz`)
  - E5 histogram-matched RGB (`results/preds/e5_ph_hist_seed{1..5}.npz`)
  - E3 ResNet50V2 fine-tuned (`results/preds/e3_resnet50v2_finetune_ph_seed{1..5}.npz`)
- Grad-CAM: computed across all 5 saved E1 models (`models/e1_smallcnn_rgb_seed{1..5}.keras`, verified to reproduce `e2_ph_seed*.npz` probabilities within `1e-4`) from the final ReLU activation layer before `GlobalAveragePooling2D` (`re_lu_5`, `re_lu_11`, `re_lu_17`, `re_lu_23`, `re_lu_29`).
- Uncertainty: 5-seed mean ± SD, 2,000-replicate paired spatial block-bootstrap 95% CIs (resampling the 249 blocks), paired t-tests, and the E4–E7 decision rule (`95% CI excludes 0` AND `|diff| > max(seed SD)`).

## Key E8 Label Audit Results (`results/tables/e8_summary.csv`)

| Arm | All test (`n=508`) | Agreed (`n=282`) | Disagreed (`n=226`) | Agreed − Disagreed [95% CI] | Paired t p | Supported? |
|---|---:|---:|---:|---:|---:|:---:|
| E2: Small CNN (zero-shot) | 0.432 ± 0.056 | 0.457 ± 0.070 | 0.334 ± 0.046 | +0.122 [+0.060, +0.180] | 0.007 | Yes |
| E5: RGB hist-match | 0.533 ± 0.036 | 0.646 ± 0.019 | 0.325 ± 0.070 | +0.321 [+0.253, +0.384] | <0.001 | Yes |
| E3: ResNet50V2 (fine-tuned) | 0.550 ± 0.020 | 0.682 ± 0.024 | 0.335 ± 0.028 | +0.347 [+0.266, +0.422] | <0.001 | Yes |

## Hint & Annotator Alignment (`results/tables/e8_hint_and_annotator_audit.csv`)
- Of 1,197 E2 tile-seed errors: **51.6%** (618) occur on verbatim-agreed tiles, **48.4%** (579) on disagreed/resolved tiles, and only **7.5%** on real-class conflicts.
- Only **22.0%** of E2 errors match the primary ESA WorldCover sampling hint (`26.4%` broad hint); **73.6%** match neither the manual label nor the broad map hint, and only **3.8%** match the non-final annotator's original label (`2.8%` are raw `Highway` predictions).

## Grad-CAM Findings (`results/tables/e8_gradcam_stats.csv`, `results/figures/e8_gradcam_failures.png`)
- Misclassified `SeaLake` tiles show the same high mean confidence (`0.784`) as correctly classified `SeaLake` (`0.783`) and broad spatial activation across uniform water (`SeaLake -> Forest` CLZ anchor: 5/5 seeds `p=0.89`, `69%` area `>=0.5`, entropy `H=1.00`; `SeaLake -> Herbaceous` CEB anchor: 5/5 seeds `p=1.00`, `45%` area, `H=0.99`).
- Misclassified `HerbaceousVegetation` tiles have higher confidence (`0.764`) and broader activation (`35.5%` area `>=0.5`, `H=0.960`) than correct ones (`0.701`, `14.0%`, `H=0.928`).
- `Industrial` correct predictions (`8.9%` area, `H=0.890`, `p=0.950`) and `Residential -> Industrial` failures (`6.9%` area, `H=0.872`, `p=0.878`) both focus sharply on large bright roof structures.

## Files
- `docs/hypotheses/E8_hypotheses.md`, `src/e8_label_audit.py`, `src/e8_gradcam.py`, `tests/test_e8_label_audit.py`.
- `results/tables/e8_summary.csv`, `e8_by_resolution.csv`, `e8_by_class_agreement.csv`, `e8_hint_and_annotator_audit.csv`, `e8_gradcam_stats.csv`, `e8_notes.md`.
- `results/figures/e8_label_audit.{png,csv}`, `results/figures/e8_gradcam_failures.{png,csv}`.
- `docs/experiment_notes/E8_SUMMARY.md`, `docs/experiment_notes/E8_methods_results_draft.md`.
