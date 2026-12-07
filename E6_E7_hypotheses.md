# E6 and E7: hypotheses and decision rule

Owner: M4. Written before running E6 (few-shot) and E7 (region-to-region).
Already seen: E2 zero-shot PH macro-F1 0.432 ± 0.056 (E1 small CNN, 5 seeds).

## Setup fixed in advance

- Start model: the E1 small CNN, seeds 1-5 (`models/e1_smallcnn_rgb_seed{s}.keras`, the same
  files E2 used; their PH test predictions match `results/preds/e2_ph_seed{s}.npz`).
- Adaptation tiles come only from `split_r1 == "adapt"`; scoring only on `split_r1 == "test"`
  (the same 508 tiles as E2). Repeated splits r1-r5 are used once, for k = 10.
- No PH validation set exists (the adapt pool is too small to split), so all training settings
  are fixed here and are not tuned on the test set:
  - "full": all layers trained, BatchNorm layers frozen (inference mode), Adam lr 1e-4.
  - "head": only the final Dense layer trained, Adam lr 1e-3.
  - 150 gradient steps, batch 16, class-balanced sampling, random flips and 90-degree rotations.
  - The 10-way EuroSAT head is kept; PH labels use their EuroSAT class index. Scoring is the E2
    protocol (Pasture -> HerbaceousVegetation, PermanentCrop -> AnnualCrop, Highway wrong).
- k = 5, 10, 25 tiles per class, plus "all" adapt tiles (209). Samples are nested (the k = 5 tiles
  are inside the k = 10 tiles, and so on). AnnualCrop has 19 and River 11 adapt tiles, so at
  k = 25 those classes use all their tiles.

## E6: few-shot

H1. Fine-tuning on k = 10 PH tiles per class raises PH macro-F1 above zero-shot (E2).
H2. The gain grows with k, with the largest step from 0 to 5-10 tiles.
H3. "full" beats "head" at every k, because the drop is partly in the features (colour and
texture), not only in the last layer.
H4. The classes E2 got worst (River, HerbaceousVegetation, SeaLake) gain the most.

## E7: region-to-region

Conditions per target region T (CEB = Cebu, CLZ = Central Luzon), all "full", all adapt tiles
of the named region, scored on T's test tiles:
zero-shot | cross-region (adapt on the other region) | same-region (adapt on T) | both regions.

H5. Cross-region adaptation still beats zero-shot (both PH scenes share tropical land cover).
H6. Same-region beats cross-region, i.e. part of the gain is scene-specific.
CEB has only 1 River and 3 Forest adapt tiles, so CEB-adapted models are expected to be weak on
those classes; per-class results for them are descriptive only.

## Decision rule (same as E4/E5)

A difference counts as supported only if (a) the 95% block-bootstrap interval of the difference
excludes zero AND (b) the difference is larger than the larger seed SD of the two arms.
Otherwise we report "no difference shown". Paired t-tests are reported alongside; with 5 seeds
the smallest two-sided exact Wilcoxon p is 0.0625.
