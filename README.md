# From EuroSAT to the Philippines: Measuring the Land-Cover Transfer Gap

CMSC 178 IP (Image Processing), UP Cebu — Group 4 (Track A: Domain Shift).

This repository contains the data cards, spatial-block splits, Philippine Sentinel-2 labelled tile benchmark (`n = 717` labelled tiles across 7 shared classes and 2 regions/seasons), training/evaluation code, saved predictions, run logs, figures, and tests for experiments **E1–E8**.

## Team & Experiment Ownership

| Member | Role / Experiments |
| :--- | :--- |
| **M1 — Illyria Dy** | E1 RGB small-CNN baseline (5 seeds), E2 zero-shot Philippine transfer, block-bootstrap CIs & statistical tests |
| **M2 — Aira Gayle Uy** | Philippine Sentinel-2 tile dataset (717 labelled RGB + 6-band MS tiles), E3 ImageNet-pretrained backbones (`MobileNetV2`, `ResNet50V2`) |
| **M3 — Hya Kanazawa** | EuroSAT Data Card & spatial-block split, E4 spectral band ablations (`RGB`, `RGB+NIR`, `RGB+NIR+SWIR`), E5 normalisation & target matching |
| **M4 — Meloshane Perater** | E6 few-shot adaptation (`k = 5, 10, 25, all`), E7 region-to-region transfer (`CEB` <-> `CLZ`) |
| **M5 — Jana Leigh Rabe** | E8 label audit & Grad-CAM error analysis, manuscript assembly & repository integration |

## Repository Structure

```text
├── README.md                    # Overview, data rules, and reproduction commands
├── requirements.txt             # Python dependencies (Python 3.12–3.13, TF 2.21, Keras 3.13+)
├── AI_USE.md                    # Consolidated AI-use disclosure (M1–M5)
├── LICENSE
├── data_card/                   # EuroSAT Data Card, 0.5° spatial-block splits, tile index, checksums
├── docs/
│   ├── ph_labelled/             # Canonical Philippine Data Card, labelling protocol, disagreement rules, AI use
│   ├── hypotheses/              # Pre-registered hypotheses & decision rules (E4/E5, E6/E7, E8)
│   └── experiment_notes/        # Per-experiment summaries and Methods/Results drafts
├── notebooks/
│   └── 01_data_card.ipynb       # Builds EuroSAT index, spatial-block split, and RGB PNG export
├── ph_tiles/                    # 717 labelled Philippine RGB PNGs (7 classes) + labels, split, SHA-256 sums
├── ph_tiles_ms/                 # 6-band Philippine multispectral tiles (.npz, .csv, metadata)
├── src/                         # All training, evaluation, adaptation, audit, and plotting scripts
├── tests/                       # Unit tests for evaluation, comparisons, MS loader, and E8 audit
├── runs/                        # Per-seed training histories (.csv) and run metadata (.json)
└── results/
    ├── tables/                  # Per-seed CSVs, summary tables, statistical comparisons, experiment notes
    ├── figures/                 # 300 dpi PNG figures paired with their source CSVs
    └── preds/                   # Saved per-seed prediction archives (.npz)
```

## Data Access & Integrity Rules

1. **Raw EuroSAT MS imagery is excluded from Git** (see `.gitignore`). Download `EuroSAT_MS.zip` from [Zenodo record 7711810](https://zenodo.org/records/7711810) (MIT licence + Copernicus Sentinel terms) and verify MD5/SHA-256 against `data_card/data_checksums.txt`.
2. **Band ordering**: EuroSAT GeoTIFFs store **B8A last** (index 12). Always select bands via `src/bands.py`.
3. **Locked splits**: Do not regenerate `data_card/splits.csv` (EuroSAT 0.5° spatial-block split; `Highway_2319` removed for 84% train overlap) or `ph_tiles/ph_split.csv` (350 Philippine 8×8 tile blocks: 209 adapt / 508 locked test).
4. **Processing-level note**: EuroSAT is top-of-atmosphere (no atmospheric correction), whereas the Philippine Sentinel-2 scenes (`T51PWM` Cebu dry, `T51PTS` Central Luzon rainy) are Level-2A surface reflectance. See `data_card/data_card.md` and `docs/ph_labelled/DATA_CARD.md`.
5. **Model weights (`.keras`)** are excluded from Git due to file size; saved prediction archives in `results/preds/` allow reproducing all tables, statistical tests, and figures directly.

## Quickstart & Reproduction

Run all commands from the repository root:

```bash
# 1. Install dependencies & verify unit tests
pip install -r requirements.txt
python -m pytest tests -q

# 2. Rebuild E1 baseline tables & figure from saved predictions
python src/rebuild_e1_tables.py
python src/make_e1_figure.py

# 3. Evaluate E2 zero-shot, E3 backbones, E4/E5 bands & normalisation (requires EuroSAT/models for training)
python src/train_baseline.py --data data --seeds 1 2 3 4 5
python src/e2_ph_eval.py
python src/train_e3_transfer.py --data data --backbone mobilenetv2 --ph-dir ph_tiles
python src/train_e3_transfer.py --data data --backbone resnet50v2 --ph-dir ph_tiles
python src/e3_eval.py
python src/e5_ph_match.py
python src/e45_ph_eval.py
python src/make_e45_figures.py

# 4. Run E6 few-shot, E7 region-to-region, and E8 label audit / Grad-CAM
python src/e6_fewshot.py
python src/e7_region.py
python src/e8_label_audit.py
python src/e8_gradcam.py
```

## Documentation & Ethics

- **EuroSAT Data Card**: `data_card/data_card.md`
- **Philippine Dataset Card & Protocol**: `docs/ph_labelled/DATA_CARD.md`, `docs/ph_labelled/LABELLING_PROTOCOL.md`, `docs/ph_labelled/DISAGREEMENT_RESOLUTION.md`
- **AI-Use Disclosure**: `AI_USE.md` and `docs/ph_labelled/AI_USE.md`
- **Licence**: `LICENSE` (Copernicus Sentinel-2 data subject to ESA Copernicus open terms; ESA WorldCover 2021 CC BY 4.0 used as a sampling hint only and not redistributed).
