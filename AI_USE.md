# AI-Use Disclosure — CMSC 178 IP Group 4

This file consolidates AI tool usage across all team members (M1–M5) for the repository, dataset preparation, experiments (E1–E8), and manuscript drafting, together with what human team members verified directly.

## M1 — Illyria Dy (E1 Baseline, E2 Zero-Shot Transfer, Bootstrap & Statistical Tests)
- **Tools / scope**: `[TBD — M1 to confirm AI tools used (if any) for E1/E2 code, evaluation scripts, or writing, and human verification steps prior to final tag.]`

## M2 — Aira Gayle Uy (Philippine Tile Dataset & E3 Pretrained Backbones)
- **Philippine dataset preparation & labelling** (detailed in `docs/ph_labelled/AI_USE.md`):
  - **Tool**: Claude (Anthropic).
  - **Used for**: Assisting with helper scripts (`g4_cut_tiles.py`, `g4_prelabel.py`, `g4_targeted_sheets.py`, `g4_label_page.py`, `g4_kappa.py`, `g4_package_B.py`); acting as the **second annotator** on the 901 examined Philippine tiles (image-only, without ESA WorldCover map hints) because no second human annotator was available; assisting with initial drafts of the labelling protocol, data card, and disagreement summary from CSV outputs.
  - **Human verification**: First-pass manual annotation of all 901 tiles, class selection and definitions, document review, and submission decisions were performed by M2.
- **E3 pretrained backbones**: `[TBD — M2 to confirm any additional AI assistance used in E3 scripts/drafts if applicable.]`

## M3 — Hya Kanazawa (EuroSAT Data Card, E4 Band Selection, E5 Normalisation)
- **Tools / scope**: AI coding assistants were used to help write and debug E4/E5 data-loading, evaluation, and plotting scripts (`src/data_ms.py`, `src/train_e4_e5.py`, `src/compare_runs.py`, `src/e5_ph_match.py`, `src/e45_ph_eval.py`, `src/make_e45_figures.py`), unit tests, and initial drafts of `docs/experiment_notes/E4_E5_methods_results_draft.md` and `docs/experiment_notes/E4_E5_SUMMARY_FOR_M5.md`.
- **Human verification**: Band mappings, pixel statistics, predictions, bootstrap checks, and all reported numbers were verified directly against the data and script outputs by M3.

## M4 — Meloshane Perater (E6 Few-Shot Adaptation, E7 Region-to-Region Transfer)
- **Tools / scope**: Claude (Anthropic) was used to help write and run the E6/E7 scripts (`src/fewshot.py`, `src/e6_fewshot.py`, `src/e7_region.py`), generate figures and tables, and draft `docs/experiment_notes/E6_E7_methods_results_draft.md` and `docs/experiment_notes/E6_E7_SUMMARY_FOR_M5.md`.
- **Human verification**: All reported numbers come directly from script outputs and were checked against the data by M4.

## M5 — Jana Leigh Rabe (E8 Label Audit, Grad-CAM Error Analysis, Repository Cleanup & Manuscript Integration)
- **Tools / scope**: Antigravity AI coding/writing assistant was used to help write the E8 label audit and Grad-CAM scripts (`src/e8_label_audit.py`, `src/e8_gradcam.py`), unit tests (`tests/test_e8_label_audit.py`), repository organization/documentation, and initial draft text (`docs/experiment_notes/E8_methods_results_draft.md`, `docs/experiment_notes/E8_SUMMARY.md`).
- **Human verification**: All reported statistics, model-prediction verification checks, Grad-CAM figures, and CSV invariants were executed and verified directly against the repository data and saved E1 `.keras` models by M5.
