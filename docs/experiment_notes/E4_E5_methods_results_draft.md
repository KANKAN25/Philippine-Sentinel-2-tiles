# E4 and E5 draft sections for the manuscript

Draft. Square brackets mark items for M5 or the group to fill in (table and figure numbers, citations, final commit hash). Numbers come directly from `results/tables/e45_*` and `results/tables/e5_ph_*`.

---

## X.X Methods: Preprocessing choices (E4 and E5)

Experiments E4 and E5 test whether changing the input bands (E4) or input scaling (E5) improves land-cover classification on EuroSAT and reduces the transfer gap to the Philippine tiles. To isolate preprocessing, every trained arm used the same small CNN architecture as E1 (three convolutional blocks of two 3×3 Conv2D–BatchNorm–ReLU layers with 32, 64 and 128 filters, MaxPooling2D after each block, global average pooling, dropout 0.3, and a 10-way softmax output; 289,642 / 289,930 / 290,506 total parameters for 3 / 4 / 6 input bands). Models were trained from scratch on the EuroSAT spatial-block training split (19,056 tiles) and evaluated on the EuroSAT validation split (3,060 tiles, 95 blocks; the EuroSAT test set remained untouched). Training settings matched E1: Adam with learning rate `1e-3`, batch size 64, up to 30 epochs, early stopping on validation loss with patience 5 and best weights restored, across five random seeds (1 to 5). Across seeds, early stopping ended training at a mean of 17.6 epochs for RGB fixed stretch, 12.0 for RGB+NIR, 12.8 for RGB+NIR+SWIR and 17.2 for RGB standardisation.

### Band selection (E4)

The 13-band EuroSAT GeoTIFFs store `B8A` last rather than after `B08` (`B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A`, recorded in `src/bands.py` and checked on a Forest tile: B04 410, B08 2612, B11 1305, B12 496). We compared three nested band sets using the same fixed reflectance stretch:
1. **RGB** (`B04, B03, B02`, 10 m) — reference arm matching E1's inputs.
2. **RGB+NIR** (`+ B08`, 10 m) — adds near-infrared, which separates vegetation and water.
3. **RGB+NIR+SWIR** (`+ B11, B12`, 20 m resampled to 10 m) — adds short-wave infrared.

On the Philippine side, the six matching bands (`B04, B03, B02, B08, B11, B12`) were re-cut at the exact positions of the 717 labelled tiles from the same Sentinel-2 Level-2A Cebu and Central Luzon scenes (`ph_tiles_ms/ph_ms_tiles.npz`), after applying the product `BOA_ADD_OFFSET` (`-1000` for both scenes, clipped at 0) and bilinearly resampling the 20 m SWIR bands to 10 m (`src/g4_cut_ms_tiles.py`). Re-applying the 0–3000 stretch to the RGB channels matched all 717 existing RGB PNGs identically.

### Normalisation and target matching (E5)

We compared five scaling methods on RGB inputs:
1. **Fixed stretch (reference):** clip raw values to `[0, 3000]`, scale linearly to `[0, 255]` (`uint8`, matching the E1 PNG export), and rescale by `1/255` inside the model. Both source and target use the same fixed bounds.
2. **Standardisation (source stats):** subtract the per-band mean and divide by the per-band standard deviation computed on the raw, unclipped EuroSAT training split (`mean = [950.8, 1044.0, 1116.4]`, `sd = [594.4, 397.0, 337.1]` for R, G, B), with no `1/255` layer inside the model. On the Philippine tiles, we first tested applying these same EuroSAT statistics to the raw unclipped Philippine RGB values (`standardise, EuroSAT stats`).
3. **Per-domain standardisation (raw, PH adapt stats):** standardise the raw unclipped Philippine RGB values using per-band mean and standard deviation estimated only from the 209 unlabelled Philippine `adapt` tiles (`mean = [1032.6, 1056.9, 811.7]`, `sd = [873.0, 784.8, 776.2]`), before scoring with the EuroSAT-standardised models.
4. **Mean/std matching (0–255 PNGs):** on the 0–255 stretched RGB PNGs, standardise Philippine pixels with the 209 unlabelled PH `adapt` tiles' per-channel mean and standard deviation, then rescale to the EuroSAT training set's 0–255 mean and standard deviation (clipped to `[0, 255]`), and score with the RGB fixed-stretch models.
5. **Histogram matching (0–255 PNGs):** build a per-channel lookup table mapping the cumulative intensity distribution of the 209 unlabelled PH `adapt` tiles to that of the stretched EuroSAT training split, apply it to the 508 Philippine test tiles, and score with the RGB fixed-stretch models.

In methods 3–5, no Philippine test tiles and no Philippine labels were used to fit any statistics. All Philippine scoring followed the E2 protocol on the 508 test tiles (249 spatial blocks, `split_r1 == "test"`): 10-way argmax mapped `Pasture -> HerbaceousVegetation` and `PermanentCrop -> AnnualCrop`, leaving `Highway` unmapped (always wrong), with macro-F1 over the 7 Philippine classes as the primary metric.

### Hypotheses, uncertainty and decision rule

Five hypotheses (H1–H5) and the decision rule were written down before running the multispectral and standardisation arms (`docs/hypotheses/E4_E5_hypotheses.md`). We report the 5-seed mean ± SD and the 95% block-bootstrap confidence interval (2,000 replicates resampling whole spatial blocks and averaging over seeds). Paired comparisons resample the same blocks for both arms. Under our pre-stated rule, a macro-F1 difference is reported as **supported** only if (a) its 95% paired block-bootstrap interval excludes zero **and** (b) its magnitude is larger than the larger of the two arms' seed standard deviations; otherwise we report "no difference shown". Per-class differences are treated as exploratory because of multiple comparisons and small class counts on the Philippine test set (26 to 110 tiles per class).

---

## X.X Results: Band ablation (E4)

Table [N] and Figure [M] (`results/figures/e4_band_ablation.png`) summarise E4 on both EuroSAT validation (10 classes) and the Philippine test set (7 classes).

On **EuroSAT validation**, RGB fixed stretch reached `0.870 ± 0.051` (95% block CI `[0.809, 0.887]`). Its large seed SD reflects a known two-mode early-stopping split: three seeds reached about `0.907` (`0.908, 0.908, 0.906`) while two stopped earlier at `0.810` and `0.820`. Adding NIR (`RGB+NIR`) gave `0.884 ± 0.017` (`[0.825, 0.904]`), a difference of `+0.014` (`[-0.016, +0.037]`) over RGB — no difference shown, so **H1 is not supported**. Exploratory per-class changes on EuroSAT showed a gain on `River` (`+0.087`, CI `[+0.052, +0.125]`) and a small drop on `Residential` (`-0.016`, CI `[-0.035, -0.000]`). Adding SWIR (`RGB+NIR+SWIR`) reached `0.908 ± 0.011` (`[0.851, 0.923]`). Against RGB, the `+0.038` gain (`[+0.016, +0.065]`) excluded zero but did not exceed the RGB seed SD (`0.051`), so it is reported as not shown under the pre-stated rule. Against `RGB+NIR`, the `+0.024` gain (`[+0.003, +0.057]`) exceeded the larger seed SD (`0.017`), giving bare support for **H2** on EuroSAT.

On the **Philippine test set**, however, extra spectral bands did **not** improve macro-F1. RGB fixed stretch scored `0.438 ± 0.046` (`[0.403, 0.470]`), matching M1's E2 baseline (`0.432 ± 0.056`) closely. `RGB+NIR` scored `0.438 ± 0.111` (`[0.401, 0.470]`; paired difference `-0.000`, CI `[-0.036, +0.031]`, no difference shown), with seed variance more than doubling (seed 4 dropped to `0.251`). `RGB+NIR+SWIR` scored `0.413 ± 0.063` (`[0.373, 0.447]`; `-0.025` vs RGB, CI `[-0.068, +0.012]`, no difference shown). Meanwhile, the 7-class domain drop (EuroSAT 7-class val minus PH test) widened from `0.492` (RGB) to `0.500` (RGB+NIR) and `0.546` (RGB+NIR+SWIR). This is consistent with **H3**: the in-domain gain from extra bands did not carry over to the Philippine scenes.

Exploratory per-class Philippine results explain why macro-F1 stayed flat or fell despite large shifts on individual classes (Figure [M]B). Adding NIR and SWIR helped the two water classes sharply: `SeaLake` rose from `0.132` (RGB) to `0.673` (RGB+NIR, `+0.541`) and `0.520` (RGB+NIR+SWIR, `+0.388`), and `River` rose from `0.147` to `0.422` (`+0.275`) and `0.542` (`+0.395`). `HerbaceousVegetation` also increased (`0.229` to `0.356` and `0.368`). At the same time, other classes broke down: `Residential` fell from `0.695` (RGB) to `0.134` with NIR (`-0.560`, misclassified mostly as `Industrial` [263/540 tile-seeds] and `HerbaceousVegetation` [223/540]), and `Forest` collapsed from `0.645` (RGB) to `0.123` with NIR+SWIR (`-0.522`; 244 of 280 tile-seeds were predicted as `HerbaceousVegetation`, with three of five seeds scoring `0.000`). `AnnualCrop` also fell from `0.462` to `0.336` (NIR) and `0.260` (NIR+SWIR). Raw band means (`results/tables/e45_ph_band_means.csv`) show large cross-domain shifts in NIR and SWIR: Philippine `Forest` tiles are much brighter in NIR (`3756` vs `2620`, often saturating the 3000 stretch ceiling) and SWIR (`B11 2063` vs `1314`, `B12 977` vs `532`), placing them close to European `HerbaceousVegetation` (`B11 2334`, `B12 1442`), and Philippine `SeaLake` tiles are much brighter in NIR/SWIR than European `SeaLake` (`B08 1219` vs `357`, `B11 987` vs `111`).

**Table [N].** E4 band ablation (small CNN, fixed stretch 0–3000 → 0–255, 5 seeds). Mean ± SD and 95% block-bootstrap CI of the seed mean.

| Band set | EuroSAT val (10-class) | PH test (7-class) | PH diff vs RGB [95% CI] | PH verdict | 7-class drop |
|---|---|---|---|---|---|
| RGB (B04, B03, B02) | 0.870 ± 0.051 [0.809, 0.887] | 0.438 ± 0.046 [0.403, 0.470] | — | Reference | 0.492 |
| RGB+NIR (+B08) | 0.884 ± 0.017 [0.825, 0.904] | 0.438 ± 0.111 [0.401, 0.470] | -0.000 [-0.036, +0.031] | Not shown | 0.500 |
| RGB+NIR+SWIR (+B11, B12) | 0.908 ± 0.011 [0.851, 0.923] | 0.413 ± 0.063 [0.373, 0.447] | -0.025 [-0.068, +0.012] | Not shown | 0.546 |

---

## X.X Results: Normalisation (E5)

Table [N+1] and Figure [M+1] (`results/figures/e5_normalisation.png`) summarise E5 on EuroSAT validation and the Philippine test set (all RGB).

On **EuroSAT validation**, raw per-band standardisation reached `0.918 ± 0.009` (`[0.863, 0.934]`) versus `0.870 ± 0.051` for fixed stretch. Although the paired difference was `+0.048` (`[+0.035, +0.060]`), it did not exceed the RGB stretch seed SD (`0.051`), so it does not pass the pre-stated decision rule. Because the three well-converged stretch seeds averaged `0.907`, most of standardisation's EuroSAT gain comes from eliminating the two poor stretch seeds rather than raising the ceiling; **H4** (equal performance) is not cleanly supported because standardisation substantially reduced seed-to-seed instability.

On the **Philippine test set**, scaling choice mattered only when target-domain statistics were used:
- Applying **EuroSAT's own standardisation statistics** to the raw Philippine RGB tiles gave `0.416 ± 0.059` (`[0.378, 0.450]`), slightly below fixed stretch (`-0.022`, CI `[-0.040, -0.006]`, not shown under the seed-SD rule `0.059`). Keeping the source statistics preserves the brightness and colour mismatch.
- **Per-domain standardisation on raw reflectance** (standardising PH with the 209 unlabelled PH `adapt` tiles) raised macro-F1 to `0.498 ± 0.033` (`[0.460, 0.534]`), a **supported** gain of `+0.060` over fixed stretch (`[+0.023, +0.098]`, max seed SD `0.046`) and `+0.082` over EuroSAT-stats standardisation (`[+0.046, +0.120]`, max seed SD `0.059`).
- **Mean/std matching on the 0–255 PNGs** gave a similar **supported** gain: `0.491 ± 0.042` (`[0.453, 0.524]`, `+0.052` vs fixed stretch, CI `[+0.014, +0.089]`).
- **Histogram matching on the 0–255 PNGs** gave the highest score: `0.533 ± 0.036` (`[0.492, 0.570]`), a **supported** gain of `+0.095` over fixed stretch (`[+0.058, +0.132]`), supporting **H5**. Against mean/std matching, histogram matching was higher by `+0.043` (`[+0.026, +0.059]`, barely clearing the `0.042` seed SD); against raw per-domain standardisation it was `+0.035` (`[+0.012, +0.056]`, just under the `0.036` seed SD, so not shown under the strict rule).

Exploratory per-class Philippine results show that almost all of the gain from target-domain normalisation came from **`SeaLake`**, which jumped from `0.132` (fixed stretch) to `0.661` (mean/std match), `0.687` (raw PH standardisation) and `0.667` (histogram match; `+0.535`). Without `SeaLake`, histogram matching averaged only about `+0.02` across the remaining six classes: `River` (`+0.184`), `HerbaceousVegetation` (`+0.098`) and `Residential` (`+0.063`) rose, while `AnnualCrop` dropped (`-0.148`, from `0.462` to `0.314`) and `Industrial` dropped under mean/std and raw standardisation (`-0.113` and `-0.114`). Channel statistics (`results/tables/e5_ph_channel_means.csv`, `e45_ph_band_means.csv`) show that Philippine tiles have a much lower blue channel than EuroSAT across every class (e.g., `SeaLake` stretched blue `57` vs `82`, raw B02 `681` vs `970`; `Forest` raw B02 `312` vs `807`). Under fixed stretch, Philippine `SeaLake` tiles were mostly predicted as `HerbaceousVegetation` (200/475 tile-seeds) or `Forest` (114/475); matching the blue-channel distribution restores water recall. The lower blue reflectance is consistent with the processing-level difference (Sentinel-2 Level-2A atmospheric correction removes Rayleigh scattering, whereas EuroSAT has no atmospheric correction), though this cause was not tested directly.

**Table [N+1].** E5 normalisation on RGB inputs (small CNN, 5 seeds). Philippine adapt statistics were fitted on the 209 unlabelled `adapt` tiles only.

| Method | Input & stats | PH test macro-F1 [95% CI] | Diff vs stretch [95% CI] | Verdict |
|---|---|---|---|---|
| Fixed stretch (reference) | 0–3000 → 0–255, fixed | 0.438 ± 0.046 [0.403, 0.470] | — | Reference |
| Standardise (EuroSAT stats) | Raw DN, EuroSAT train stats | 0.416 ± 0.059 [0.378, 0.450] | -0.022 [-0.040, -0.006] | Not shown |
| Mean/std match | 0–255 PNG, PH adapt → EuroSAT | 0.491 ± 0.042 [0.453, 0.524] | +0.052 [+0.014, +0.089] | Supported |
| Standardise (PH adapt stats) | Raw DN, PH adapt stats | 0.498 ± 0.033 [0.460, 0.534] | +0.060 [+0.023, +0.098] | Supported |
| Histogram match | 0–255 PNG, PH adapt → EuroSAT | 0.533 ± 0.036 [0.492, 0.570] | +0.095 [+0.058, +0.132] | Supported |

---

### Limitations specific to E4 and E5 (for the Discussion)

1. **Processing-level mismatch is confounded with geography.** EuroSAT has no atmospheric correction (Level-1C-like), whereas the Philippine tiles are Level-2A surface reflectance (after `BOA_ADD_OFFSET = -1000`). Both the failure of extra bands on Philippine tiles and the strong blue-channel shift are consistent with this difference, but we did not download Level-1C Philippine scenes to separate atmospheric correction from tropical land-cover differences.
2. **Stretch saturation and resampling in E4.** The fixed 0–3000 stretch clips bright pixels, especially Philippine `Forest` NIR (mean `3756`), and the 20 m SWIR bands (`B11, B12`) were bilinearly resampled to 10 m. We did not train a standardised multispectral model (`RGB+NIR+SWIR + standardise`), so we cannot tell whether unclipped standardisation would prevent the Forest SWIR collapse.
3. **Adapt-set scope in E5.** Target-domain statistics were fitted on 209 unlabelled tiles from the same two scenes (Cebu and Central Luzon) as the test split, though from disjoint spatial blocks. Whether statistics fitted on a different scene or season would transfer as well was not tested.
4. **Seed instability and small target classes.** Two of five RGB stretch seeds converged poorly on EuroSAT (`0.810, 0.820`), inflating the reference seed SD (`0.051`) and preventing moderate EuroSAT gains from passing the strict decision rule. On the Philippine test set, `River` (26 tiles) and `AnnualCrop` (50 tiles) are small, so per-class shifts are exploratory only.
5. **EuroSAT side reported on validation.** Consistent with E2 and E3, EuroSAT E4/E5 numbers are reported on the 3,060-tile spatial validation split; the locked EuroSAT test set was not touched.
