# E6 and E7 summary for the manuscript (for M5)

Owner: M4 (MELO). Experiments E6 (few-shot) and E7 (region-to-region). Everything below was run; nothing is planned-only. Full Methods and Results text: `docs/experiment_notes/E6_E7_methods_results_draft.md`. Hypotheses fixed before running: `docs/hypotheses/E6_E7_hypotheses.md`.

## 1. One-paragraph answer
A few labelled Philippine tiles fix most of the zero-shot drop. Fine-tuning the E1 small CNN on just 5 tiles per class (35 tiles) raised PH macro-F1 from 0.432 (E2) to 0.693 (+0.261, 95% CI 0.224 to 0.298); 10 per class gave 0.725, and more tiles gave no reliable further gain (all 209 tiles: 0.740). Fine-tuning all layers beat fine-tuning only the last layer by about 0.08 to 0.13. Across regions, adapting on Luzon tiles helped on Cebu (+0.13) and vice versa (+0.16), but adapting on the target region itself was much better (a further +0.20 on Cebu and +0.12 on Luzon).

## 2. Final tables (5 seeds)

E6 (`results/tables/e6_summary.csv`), test = the same 508 PH tiles as E2:

| Mode | k per class (tiles) | PH macro-F1 (mean ± SD) | 95% CI | Gain over E2 | CI of gain |
|---|---|---|---|---|---|
| Zero-shot (E2) | 0 | 0.432 ± 0.056 | 0.395-0.464 | - | - |
| Full fine-tune | 5 (35) | 0.693 ± 0.042 | 0.655-0.726 | +0.261 | 0.224 to 0.298 |
| Full fine-tune | 10 (70) | 0.725 ± 0.005 | 0.685-0.761 | +0.293 | 0.256 to 0.330 |
| Full fine-tune | 25* (155) | 0.741 ± 0.018 | 0.702-0.776 | +0.309 | 0.271 to 0.346 |
| Full fine-tune | all (209) | 0.740 ± 0.022 | 0.700-0.775 | +0.308 | 0.269 to 0.346 |
| Last layer only | 5 / 10 / 25 / all | 0.614 / 0.616 / 0.613 / 0.618 | - | about +0.18 | all above 0 |

*k = 25 uses all 19 AnnualCrop and 11 River adapt tiles. All gains: paired t p < 0.001.

E7 (`results/tables/e7_summary.csv`, `e7_comparisons.csv`):

| Test on | Zero-shot | Cross-region | Same-region | Both regions |
|---|---|---|---|---|
| Cebu (244 tiles) | 0.396 ± 0.064 | 0.528 ± 0.059 (adapt on Luzon, 106 tiles) | 0.731 ± 0.033 (103 tiles) | 0.687 ± 0.018 |
| Luzon (264 tiles) | 0.451 ± 0.079 | 0.606 ± 0.036 (adapt on Cebu, 103 tiles) | 0.722 ± 0.024 (106 tiles) | 0.701 ± 0.033 |

Supported differences: cross-region > zero-shot (Cebu +0.132, CI 0.087 to 0.180; Luzon +0.155, CI 0.109 to 0.197) and same-region > cross-region (Cebu +0.203, CI 0.142 to 0.268; Luzon +0.117, CI 0.075 to 0.162). Both-regions vs same-region: no difference shown.

## 3. What can and cannot be claimed
Can say:
- Few-shot adaptation clearly beats zero-shot at every k, on every one of the 5 block splits (gain at k = 10: +0.306 ± 0.037 over splits).
- Most of the gain comes from the first 5 tiles per class; beyond that, no reliable further gain.
- Fine-tuning all layers beats fine-tuning only the last layer at every k.
- The worst E2 classes gained the most (HerbaceousVegetation 0.15 to 0.70, SeaLake 0.26 to 0.80, River 0.14 to 0.46 at k = 10). River is still the weakest class.
- Adapting on one PH region helps the other, but same-region adaptation is clearly better.
- 35 PH tiles with the small CNN (0.693) scored higher than the best E3 model (0.550), on the same test tiles (not formally tested; say "higher", not "significantly higher").

Do not say:
- That k = 10 or k = 25 is significantly better than k = 5 (steps are smaller than the seed SD).
- That more than ~200 PH tiles would not help (we could not test it; River has only 11 adapt tiles).
- That the E7 difference is purely geographic: Cebu is an April (dry season) scene and Luzon an October (wet season) scene, so region and season are mixed.
- That combining both regions helps or hurts (no difference shown).
- Anything about Cebu River F1 (only 4 test tiles and 1 adapt tile).

## 4. Figures
- `results/figures/e6_macro_f1_vs_k.png`: macro-F1 vs k, full vs last-layer, CIs and seed dots.
- `results/figures/e6_per_class_f1.png`: per-class F1 vs k (full fine-tuning).
- `results/figures/e7_region_to_region.png`: four treatments per test region.

## 5. How to rerun
From the repo root, with `models/e1_smallcnn_rgb_seed{1..5}.keras` in place (from Illyria's Drive, `models` subfolder):
`python src/e6_fewshot.py` then `python src/e7_region.py`. Each fine-tune takes about 10 s on CPU; saved predictions in `results/preds/e6_*` and `e7_*` are reused if present.

## 6. AI-use note (for `AI_USE.md`)
An AI assistant (Claude, by Anthropic) was used to help write and run the E6/E7 scripts (`src/fewshot.py`, `src/e6_fewshot.py`, `src/e7_region.py`), make the figures and tables, and draft `docs/experiment_notes/E6_E7_methods_results_draft.md` and this summary. All reported numbers come directly from the script outputs and were checked against the data by M4.
