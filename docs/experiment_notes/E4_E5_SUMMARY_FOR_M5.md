# E4 and E5 summary for the manuscript (for M5)

Experiments **E4** (band ablation: RGB vs RGB+NIR vs RGB+NIR+SWIR) and **E5** (normalisation: fixed stretch vs standardisation vs mean/std matching vs histogram matching), evaluated on both **EuroSAT validation** (3,060 tiles, 95 blocks, 10 classes) and the **Philippine test set** (508 tiles, 249 blocks, 7 classes, E2 scoring). Everything below was run over 5 seeds (1–5); nothing is planned-only.

## 1. One-paragraph answer

Adding NIR and SWIR bands modestly improved EuroSAT validation macro-F1 (from `0.870 ± 0.051` to `0.884 ± 0.017` for RGB+NIR and `0.908 ± 0.011` for RGB+NIR+SWIR; only SWIR over NIR `+0.024` passed our pre-stated decision rule), but gave **no macro-F1 gain on the Philippine test tiles** (`0.438`, `0.438`, `0.413`), where water classes (`SeaLake`, `River`) improved sharply while `Residential` (with NIR) and `Forest` (with SWIR) collapsed. For normalisation (RGB), keeping source scaling did not help on the Philippines (fixed stretch `0.438 ± 0.046`, EuroSAT-stats standardisation `0.416 ± 0.059`), whereas aligning target pixel distributions using 209 unlabelled Philippine `adapt` tiles produced supported gains: `+0.052` for mean/std matching (`0.491 ± 0.042`), `+0.060` for raw per-domain standardisation (`0.498 ± 0.033`), and `+0.095` for histogram matching (`0.533 ± 0.036`). Almost the entire target gain came from `SeaLake` (`+0.53`), linked to a large blue-channel shift between Philippine L2A and EuroSAT imagery; a gap of roughly `0.40` macro-F1 still remained.

## 2. Hypothesis scorecard (`docs/hypotheses/E4_E5_hypotheses.md`)

Decision rule: **supported** iff 95% paired block-bootstrap CI excludes 0 **and** `|diff| > max(sd_A, sd_B)`.

| ID  | Pre-stated hypothesis                      | Outcome                     | Key numbers                                                                              |
| --- | ------------------------------------------ | --------------------------- | ---------------------------------------------------------------------------------------- |
| H1  | RGB+NIR > RGB on EuroSAT                   | **Not supported**           | `+0.014 [-0.016, +0.037]`, max SD `0.051`                                                |
| H2  | RGB+NIR+SWIR > RGB+NIR on EuroSAT          | **Supported (barely)**      | `+0.024 [+0.003, +0.057]`, max SD `0.017`                                                |
| H3  | Extra-band gain smaller on PH than EuroSAT | **Consistent / no PH gain** | PH: `-0.000` (NIR), `-0.025` (NIR+SWIR); 7-class drop widened `0.492 -> 0.546`           |
| H4  | Standardise ≈ stretch on EuroSAT           | **Not cleanly supported**   | `+0.048 [+0.035, +0.060]`, max SD `0.051` (rule: not shown; removes 2 bad stretch seeds) |
| H5  | Histogram matching > fixed stretch on PH   | **Supported**               | `0.533` vs `0.438`, `+0.095 [+0.058, +0.132]`, max SD `0.046`                            |

## 3. Main tables

### EuroSAT validation (10 classes, 3,060 tiles, 95 blocks)

| Arm                        | Macro-F1 (mean ± SD) | 95% block CI   | Diff vs RGB stretch [95% CI] | Verdict                                         |
| -------------------------- | -------------------- | -------------- | ---------------------------- | ----------------------------------------------- |
| RGB fixed stretch          | 0.870 ± 0.051        | [0.809, 0.887] | —                            | Reference                                       |
| RGB+NIR fixed stretch      | 0.884 ± 0.017        | [0.825, 0.904] | +0.014 [-0.016, +0.037]      | Not shown                                       |
| RGB+NIR+SWIR fixed stretch | 0.908 ± 0.011        | [0.851, 0.923] | +0.038 [+0.016, +0.065]      | Not shown vs RGB; **supported vs NIR (+0.024)** |
| RGB standardise (raw)      | 0.918 ± 0.009        | [0.863, 0.934] | +0.048 [+0.035, +0.060]      | Not shown (RGB stretch SD 0.051)                |

### Philippine test (7 classes, 508 tiles, 249 blocks, E2 scoring)

| Experiment | Arm                                   | PH macro-F1 (mean ± SD) | 95% block CI   | CEB / CLZ     | Diff vs RGB stretch [95% CI] | Verdict       |
| ---------- | ------------------------------------- | ----------------------- | -------------- | ------------- | ---------------------------- | ------------- |
| Ref        | RGB fixed stretch (`none`)            | 0.438 ± 0.046           | [0.403, 0.470] | 0.429 / 0.439 | —                            | Reference     |
| E4         | RGB+NIR fixed stretch                 | 0.438 ± 0.111           | [0.401, 0.470] | 0.415 / 0.394 | -0.000 [-0.036, +0.031]      | Not shown     |
| E4         | RGB+NIR+SWIR fixed stretch            | 0.413 ± 0.063           | [0.373, 0.447] | 0.332 / 0.412 | -0.025 [-0.068, +0.012]      | Not shown     |
| E5         | RGB standardise (EuroSAT stats, raw)  | 0.416 ± 0.059           | [0.378, 0.450] | 0.372 / 0.430 | -0.022 [-0.040, -0.006]      | Not shown     |
| E5         | RGB mean/std match (PH adapt, PNG)    | 0.491 ± 0.042           | [0.453, 0.524] | —             | +0.052 [+0.014, +0.089]      | **Supported** |
| E5         | RGB standardise (PH adapt stats, raw) | 0.498 ± 0.033           | [0.460, 0.534] | 0.417 / 0.534 | +0.060 [+0.023, +0.098]      | **Supported** |
| E5         | RGB histogram match (PH adapt, PNG)   | 0.533 ± 0.036           | [0.492, 0.570] | —             | +0.095 [+0.058, +0.132]      | **Supported** |

## 4. What can and cannot be claimed

**Can say (Confirmed):**

- Extra bands (NIR, SWIR) did not improve zero-shot Philippine macro-F1 under the fixed 0–3000 stretch; they helped water classes (`SeaLake`, `River`) while hurting `Residential` (NIR) and `Forest` (SWIR).
- Target-domain normalisation fitted on unlabelled Philippine `adapt` tiles (mean/std match, raw PH standardisation, histogram matching) gave supported macro-F1 gains (`+0.052` to `+0.095`), driven primarily by `SeaLake` (`+0.53`).
- Applying EuroSAT's own raw standardisation statistics directly to Philippine tiles did not help (`0.416` vs `0.438`).
- Philippine tiles have lower blue reflectance across all 7 classes (`e5_ph_channel_means.csv`, `e45_ph_band_means.csv`) and brighter NIR/SWIR in `Forest` and `SeaLake`.

**Do not say:**

- Do not claim RGB+NIR+SWIR or RGB standardise "significantly beat" RGB stretch on EuroSAT (both failed the pre-stated `|diff| > max seed SD` rule because of RGB stretch's `0.051` SD).
- Do not claim histogram matching beats raw PH standardisation under the strict decision rule (`+0.035 [+0.012, +0.056]`, max SD `0.036`).
- Do not claim atmospheric correction (L2A vs L1C) is _proven_ to cause the blue/SWIR shift — say it is _consistent with_ the processing-level difference (untested).
- Do not treat per-class differences as confirmatory — label them exploratory.

## 5. Where everything is (repo paths)

- **Manuscript draft:** `docs/experiment_notes/E4_E5_methods_results_draft.md`
- **Hypotheses (locked):** `docs/hypotheses/E4_E5_hypotheses.md`
- **Scripts:** `src/data_ms.py`, `src/train_e4_e5.py`, `src/compare_runs.py`, `src/rebuild_e45_tables.py`, `src/e5_ph_match.py`, `src/e45_ph_eval.py`, `src/make_e45_figures.py`
- **Tests:** `tests/test_data_ms.py`, `tests/test_compare_runs.py`, `tests/test_evaluate.py` (15 tests pass)
- **Figures (300 dpi + backing CSVs):**
  - `results/figures/e4_band_ablation.png` (`e4_band_ablation_macro.csv`, `e4_ph_per_class.csv`)
  - `results/figures/e5_normalisation.png` (`e5_ph_macro.csv`, `e5_ph_per_class.csv`)
- **Tables:**
  - EuroSAT: `results/tables/e45_{rgb_stretch,rgbnir_stretch,rgbnirswir_stretch,rgb_standardise}_val_{per_seed,summary}.csv`, `results/tables/e45_eurosat_*_vs_*.csv`, `results/tables/e45_rgb_standardise_norm_stats.json`
  - PH E4/E5 multispectral & raw standardise: `results/tables/e45_ph_{per_seed,summary,comparisons,band_means}.csv`
  - PH E5 PNG matching: `results/tables/e5_ph_{per_seed,summary,vs_none,channel_means}.csv`
- **Run logs & metadata:** `runs/e45_*_seed*.csv`, `runs/e45_*_val_meta.json`
- **Predictions:** `results/preds/e45_*_val.npz`, `results/preds/e45_ph_*_seed*.npz`, `results/preds/e5_ph_*_seed*.npz` (saved `.keras` models and raw caches stay outside git, matching group convention)

## 6. How to reproduce

```bash
# 1. Train EuroSAT E4/E5 arms (5 seeds each; requires EuroSAT_MS)
python src/train_e4_e5.py --ms-root <EuroSAT_MS> --bands RGB --norm stretch --seeds 1 2 3 4 5
python src/train_e4_e5.py --ms-root <EuroSAT_MS> --bands RGB+NIR --norm stretch --seeds 1 2 3 4 5
python src/train_e4_e5.py --ms-root <EuroSAT_MS> --bands RGB+NIR+SWIR --norm stretch --seeds 1 2 3 4 5
python src/train_e4_e5.py --ms-root <EuroSAT_MS> --bands RGB --norm standardise --seeds 1 2 3 4 5

# 2. Score on Philippine tiles (no retraining)
python src/e5_ph_match.py
python src/e45_ph_eval.py

# 3. Generate 300 dpi figures and CSVs
python src/make_e45_figures.py

# 4. Run unit tests
python -m pytest tests -q
```

## 7. AI-use note (for `AI_USE.md`)

AI coding assistants were used to help write and debug the E4/E5 data loading, evaluation and plotting scripts (`src/data_ms.py`, `src/train_e4_e5.py`, `src/compare_runs.py`, `src/e5_ph_match.py`, `src/e45_ph_eval.py`, `src/make_e45_figures.py`), unit tests, and initial drafts of `docs/experiment_notes/E4_E5_methods_results_draft.md` and this summary. Band mappings, pixel statistics, predictions, bootstrap checks and all reported numbers were verified directly against the data and script outputs by M3.
