# E6 and E7 draft sections for the manuscript

Draft by M4. Square brackets mark things M5 or the group should fill in or check (citations, table and figure numbers, final wording). Numbers are from `results/tables/e6_summary.csv`, `e6_full_vs_head.csv`, `e6_k_steps.csv`, `e6_repeated_splits.csv`, `e6_per_class_full.csv`, `e7_summary.csv` and `e7_comparisons.csv`. Hypotheses and settings were fixed before running, in `docs/hypotheses/E6_E7_hypotheses.md`.

---

## X.X Methods: Few-shot adaptation (E6) and region-to-region adaptation (E7)

E2 showed that the E1 small CNN loses most of its accuracy on Philippine tiles. E6 asks how many labelled Philippine tiles are needed to recover that loss, and E7 asks whether tiles from one Philippine region help in another.

**Starting models and data.** Both experiments start from the five E1 small CNN models (seeds 1 to 5), the same files used in E2; we checked that they reproduce the E2 predictions exactly. Adaptation tiles were taken only from the adaptation side of the main Philippine split (`split_r1 == "adapt"`, 209 tiles), and every model was scored on the same 508 test tiles as E2 (249 spatial blocks). Because whole 8 x 8-tile blocks are assigned to one side, no adaptation tile shares a block with a test tile. The adaptation pool is too small to hold out a validation set, so all training settings were fixed in advance and none were tuned on the test set.

**Adaptation procedure.** Each E1 model was loaded and trained further on the chosen Philippine tiles, keeping its 10-way EuroSAT output layer; each Philippine label was trained as the EuroSAT class of the same name. We compared two modes. In *full* fine-tuning all layers were updated with Adam at a learning rate of 1e-4. In *head-only* fine-tuning only the final dense layer was updated, with Adam at 1e-3. In both modes the batch-normalization layers were kept frozen (inference mode), because the batches were small. Training ran for a fixed 150 gradient steps with a batch size of 16. Batches were drawn with class-balanced sampling (each class equally likely), and each tile was randomly flipped and rotated by a multiple of 90 degrees. The fixed step count means every k received the same training budget.

**E6 design.** For each seed we drew, separately per class, a random order of the adaptation tiles and took the first k tiles per class, for k = 5, 10 and 25, plus all 209 adaptation tiles ("all"). The samples are therefore nested: the k = 5 tiles are contained in the k = 10 tiles, and so on. AnnualCrop has only 19 and River only 11 adaptation tiles, so at k = 25 these classes used all their tiles (155 tiles in total). The E2 zero-shot result is the k = 0 point. To check that the result does not depend on one particular split, we repeated k = 10 full fine-tuning on the four other block splits in `ph_split.csv` (r2 to r5, seed r on split r), each scored against zero-shot on its own test side.

**E7 design.** The labelled tiles come from two Sentinel-2 scenes: Cebu (CEB, tile T51PWM, 25 April 2026) and Luzon (CLZ, tile T51PTS, 15 October 2026). For each target region we scored that region's test tiles (CEB 244 tiles, CLZ 264) under four treatments, all using full fine-tuning: zero-shot (E2); *cross-region*, adapted on all adaptation tiles of the other region; *same-region*, adapted on all adaptation tiles of the target region; and *both regions*, adapted on all 209 tiles (the E6 "all" models). The two regional pools are of similar size (CEB 103 tiles, CLZ 106) but differ in class make-up: CEB has only 1 River and 3 Forest adaptation tiles, against 10 and 22 for CLZ (`results/tables/e7_adapt_tiles_per_region.csv`).

**Evaluation and statistics.** Scoring followed the E2 protocol exactly: argmax over the 10 EuroSAT classes, Pasture counted as HerbaceousVegetation and PermanentCrop as AnnualCrop, and Highway counted as an error; the primary metric is macro-F1 over the seven Philippine classes. We report the mean and standard deviation over the five seeds, and 95% confidence intervals from a block bootstrap of the seed-mean (2,000 replicates, whole spatial blocks resampled). For comparisons the same resampled blocks were used for both arms, so differences are paired. We also report paired t-tests across seeds. As in E4/E5, a difference counts as supported only if its bootstrap interval excludes zero *and* it is larger than the larger seed SD of the two arms. All runs used Python 3.13, TensorFlow 2.22 and Keras 3.16 on CPU; settings are recorded in `runs/e6_meta.json` and `runs/e7_meta.json`. [Cite the repository commit of the merged pull request.]

---

## X.X Results: Few-shot adaptation (E6)

A small number of labelled Philippine tiles recovered most of the zero-shot loss (Figure [E6a], Table [N]). With full fine-tuning on only 5 tiles per class (35 tiles), Philippine macro-F1 rose from 0.432 ± 0.056 (E2) to 0.693 ± 0.042, a gain of +0.261 (95% CI 0.224 to 0.298, paired t-test p < 0.001). At k = 10 it reached 0.725 ± 0.005 (+0.293, CI 0.256 to 0.330), at k = 25 0.741 ± 0.018, and with all 209 adaptation tiles 0.740 ± 0.022. Every adapted model was clearly above zero-shot.

Almost all of the gain came from the first five tiles per class. The step from k = 0 to 5 added 0.261; the later steps added +0.031 (5 to 10, CI 0.017 to 0.049), +0.016 (10 to 25, CI 0.003 to 0.029) and -0.001 (25 to all, CI -0.011 to 0.008). The first two of these later steps have intervals above zero but are smaller than the seed SD, so under our decision rule we do not count them as supported: beyond five tiles per class, more Philippine tiles gave no reliable further gain.

Full fine-tuning was better than updating only the last layer at every k (Table [N+1]). Head-only adaptation gave a smaller gain that did not grow with k (0.614 to 0.618 for all k, about +0.18 over zero-shot). The advantage of full fine-tuning was +0.079 at k = 5 (CI 0.055 to 0.106, p = 0.006) and +0.108 to +0.128 at larger k (all p ≤ 0.010). This suggests that part of the EuroSAT-to-Philippines shift lies in the learned features (colour and texture), not only in the final class boundaries.

The result does not depend on the particular block split. Over the five splits, k = 10 full fine-tuning gained +0.306 ± 0.037 over zero-shot on the same test tiles (range 0.271 to 0.361), with adapted macro-F1 between 0.690 and 0.747 (`results/tables/e6_repeated_splits.csv`).

The classes that failed most in E2 gained the most (Figure [E6b]). At k = 10, HerbaceousVegetation rose from 0.146 to 0.696, SeaLake from 0.260 to 0.801 and River from 0.139 to 0.459. Forest (0.526 to 0.798) and AnnualCrop (0.454 to 0.690) also improved. Industrial, which E2 already handled well, did not change reliably (0.772 to 0.802, CI of the gain -0.002 to 0.060). River stayed the weakest class at every k (0.46 to 0.55); it has the fewest adaptation tiles (11) and test tiles (26). Per-class results are descriptive and were not tested for significance.

For context, full fine-tuning of the small CNN on 35 Philippine tiles (0.693) scored higher than the best ImageNet-pretrained model of E3 with no Philippine tiles (ResNet50V2 fine-tuned on EuroSAT, 0.550), on the same test tiles. We did not test this difference formally, but it indicates that a handful of in-domain labels mattered more here than a stronger pretrained backbone.

**Table [N].** E6: Philippine test macro-F1 (mean ± SD over 5 seeds; 95% block-bootstrap CI) and gain over zero-shot (paired by seed).

| Mode | k per class (tiles) | PH macro-F1 | 95% CI | Gain over E2 [95% CI] | Paired t p |
|---|---|---|---|---|---|
| Zero-shot (E2) | 0 (0) | 0.432 ± 0.056 | 0.395-0.464 | - | - |
| Full | 5 (35) | 0.693 ± 0.042 | 0.655-0.726 | +0.261 [0.224, 0.298] | < 0.001 |
| Full | 10 (70) | 0.725 ± 0.005 | 0.685-0.761 | +0.293 [0.256, 0.330] | < 0.001 |
| Full | 25* (155) | 0.741 ± 0.018 | 0.702-0.776 | +0.309 [0.271, 0.346] | < 0.001 |
| Full | all (209) | 0.740 ± 0.022 | 0.700-0.775 | +0.308 [0.269, 0.346] | < 0.001 |
| Head only | 5 (35) | 0.614 ± 0.058 | 0.574-0.647 | +0.182 [0.151, 0.209] | < 0.001 |
| Head only | 10 (70) | 0.616 ± 0.054 | 0.576-0.651 | +0.184 [0.155, 0.212] | < 0.001 |
| Head only | 25* (155) | 0.613 ± 0.054 | 0.574-0.647 | +0.181 [0.152, 0.208] | < 0.001 |
| Head only | all (209) | 0.618 ± 0.053 | 0.580-0.652 | +0.186 [0.157, 0.213] | < 0.001 |

*At k = 25, AnnualCrop (19) and River (11) use all their adaptation tiles.

---

## X.X Results: Region-to-region adaptation (E7)

Adapting on one Philippine region helped in the other, but much less than adapting on the target region itself (Figure [E7], Table [N+2]). On Cebu test tiles, zero-shot macro-F1 was 0.396 ± 0.064; cross-region adaptation on Luzon tiles raised it to 0.528 ± 0.059 (+0.132, CI 0.087 to 0.180, p = 0.037), and same-region adaptation on Cebu tiles to 0.731 ± 0.033, a further +0.203 over cross-region (CI 0.142 to 0.268, p = 0.004). On Luzon test tiles the pattern was the same: 0.451 ± 0.079 zero-shot, 0.606 ± 0.036 cross-region (+0.155, CI 0.109 to 0.197, p = 0.007) and 0.722 ± 0.024 same-region (+0.117 over cross-region, CI 0.075 to 0.162, p = 0.002). All four of these differences are supported. Of the total gain from same-region adaptation, cross-region adaptation recovered about 40% on Cebu (0.132 of 0.335) and about 57% on Luzon (0.155 of 0.272).

Adding the other region's tiles to the target region's own tiles did not help. Models adapted on both regions scored slightly below same-region models (Cebu -0.044, CI -0.092 to 0.008; Luzon -0.021, CI -0.046 to 0.000), and neither difference is supported. With a fixed training budget, the other region's tiles take up part of each batch, which may explain the small, non-significant drop.

Per class (`results/tables/e7_summary.csv`), cross-region adaptation failed mainly where the source region lacked or differed in a class. Models adapted on Cebu, which has 3 Forest and 1 River adaptation tiles, reached only 0.41 River F1 on Luzon (0.66 same-region), and their Luzon HerbaceousVegetation F1 (0.09) was below zero-shot (0.15). In the other direction, Luzon-adapted models reached 0.32 HerbaceousVegetation and 0.51 AnnualCrop F1 on Cebu, against 0.84 and 0.85 with Cebu tiles. Per-class values are descriptive; Cebu has only 4 River test tiles, so its River F1 is unreliable.

**Table [N+2].** E7: macro-F1 on each region's test tiles (mean ± SD over 5 seeds; 95% block-bootstrap CI). All adapted models use full fine-tuning.

| Test region | Treatment | Adaptation tiles | PH macro-F1 | 95% CI |
|---|---|---|---|---|
| Cebu (244 tiles) | Zero-shot (E2) | 0 | 0.396 ± 0.064 | 0.343-0.446 |
| | Cross-region (adapt on Luzon) | 106 | 0.528 ± 0.059 | 0.465-0.586 |
| | Same-region (adapt on Cebu) | 103 | 0.731 ± 0.033 | 0.652-0.806 |
| | Both regions | 209 | 0.687 ± 0.018 | 0.619-0.750 |
| Luzon (264 tiles) | Zero-shot (E2) | 0 | 0.451 ± 0.079 | 0.414-0.486 |
| | Cross-region (adapt on Cebu) | 103 | 0.606 ± 0.036 | 0.556-0.649 |
| | Same-region (adapt on Luzon) | 106 | 0.722 ± 0.024 | 0.669-0.772 |
| | Both regions | 209 | 0.701 ± 0.033 | 0.650-0.745 |

---

### Limitations specific to E6 and E7 (for the Discussion)

- **No validation set.** All training settings (150 steps, learning rates, augmentation) were fixed in advance rather than tuned, so they may not be the best possible; other settings could give somewhat different absolute numbers. They were the same for every k and region, so the comparisons are fair.
- **Small adaptation pool.** k = 25 and "all" are capped by the 11 River and 19 AnnualCrop adaptation tiles, so we cannot say how performance behaves with many more Philippine labels.
- **Region and season are confounded.** The Cebu scene is from April (dry season) and the Luzon scene from October (wet season), so E7's "region" effect also includes differences in season, vegetation state and atmosphere, and the two regional pools have different class mixes. E7 cannot separate these.
- **Same labels, same scenes.** Adaptation and test tiles come from the same two scenes (different blocks), so E6 shows how well adaptation works within these scenes, not on new dates or places. E7 is a first, partial check of the latter.
- **Highway mapping.** As in E2 and E3, the adapted models keep the 10-way output, and a Highway prediction counts as an error.
