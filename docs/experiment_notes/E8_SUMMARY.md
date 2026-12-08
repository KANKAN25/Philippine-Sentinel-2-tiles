# E8 and Grad-CAM summary for the manuscript (M5)

Owner: M5 (Rabe). Experiment E8 (label audit separating label ambiguity from domain shift) and Grad-CAM error analysis on the locked 508 Philippine test tiles. Everything below was run over all 5 seeds; nothing is planned-only. Full Methods and Results text: `docs/experiment_notes/E8_methods_results_draft.md`. Hypotheses fixed before running: `docs/hypotheses/E8_hypotheses.md`.

## 1. One-paragraph answer
Auditing E2, E5 (histogram matching), and E3 (ResNet50V2 fine-tuned) against the annotation record shows that **both** domain shift and label ambiguity shape Philippine test error, in distinct ways. Every model scored reliably higher on verbatim-agreed test tiles (`n = 282`, 55.5%) than on disagreed/rule-resolved tiles (`n = 226`, 44.5%): E2 `0.457 vs 0.334` (`+0.122`, CI `[+0.060, +0.180]`, $p = 0.007$), E5 `0.646 vs 0.325` (`+0.321`), and E3 `0.682 vs 0.335` (`+0.347`, both $p < 0.001$). Notably, all three models stalled near `0.33` macro-F1 on disagreed tiles (and `0.25–0.26` on one-annotator-unsure tiles), meaning almost all gains from histogram matching and ResNet50V2 accrued on cleanly agreed tiles. Yet even on verbatim-agreed tiles alone, E2 remained `0.469` below EuroSAT validation (`0.457 vs 0.926`), and `73.6%` of E2 errors matched neither the manual label nor the ESA WorldCover sampling hint (`3.8%` matched the non-final annotator), confirming that the zero-shot collapse is primarily domain shift rather than annotation error. Grad-CAM across all 5 E1 seeds confirms this visually: misclassified `SeaLake` tiles elicit diffuse, overconfident (`p = 0.784`) activation across uniform water (consistent with E5's blue-channel shift), whereas `Residential -> Industrial` errors localize tightly (`6.9%` area `>= 0.5`) onto bright roof clusters.

## 2. Hypothesis scorecard (`docs/hypotheses/E8_hypotheses.md`)

| ID | Pre-stated hypothesis | Outcome | Key numbers |
|---|---|---|---|
| H1 | Agreed tiles > disagreed tiles across E2, E5, E3 | **Supported (all 3)** | E2 `+0.122`, E5 `+0.321`, E3 `+0.347` (all CIs > 0, > seed SD, $p \le 0.007$) |
| H2 | Large E2 drop persists on agreed tiles alone | **Supported** | E2 agreed macro-F1 `0.457 ± 0.070` vs EuroSAT val `0.926` (drop `0.469`) |
| H3 | Minority of E2 errors match WorldCover hint / other annotator | **Supported** | `22.0%` primary hint (`26.4%` broad), `3.8%` non-final annotator, `73.6%` neither |
| H4 | Grad-CAM shows diffuse water/vegetation shift vs sharp built-up cues | **Consistent** | `SeaLake` errors diffuse (`25.8%` avg; `45%–69%` on top failures, `H=0.99–1.00`); `Industrial`/`Res->Ind` sharp (`6.9%–8.9%`, `H=0.87–0.89`) |

## 3. What can and cannot be claimed
Can say:
- Annotation disagreement creates a hard ceiling near `0.33` macro-F1 across E2, E5, and E3; histogram matching (`0.646`) and ResNet50V2 (`0.682`) substantially narrow the gap on cleanly agreed tiles (`n = 282`).
- Label noise does **not** explain the zero-shot collapse: over half (`51.6%`) of E2 errors occur on verbatim-agreed tiles, and `73.6%` match neither manual labels nor broad ESA WorldCover hints.
- Grad-CAM reveals two distinct error regimes: diffuse colour-shift misclassifications on water and tropical vegetation versus localized roof-feature confusion (`Residential -> Industrial`) and surrounding-land confusion on narrow rivers.

Do not say:
- That agreed-tile macro-F1 (`0.457` / `0.682`) represents unbiased nationwide performance (excluding disagreed tiles selectively retains visually unambiguous scenes).
- That Grad-CAM proves a causal mechanism on its own (treat it as a visual diagnostic paired with E5's pixel statistics).

## 4. AI-use note (for `AI_USE.md`)
An AI coding assistant (Antigravity) was used to help write the E8 label audit and Grad-CAM scripts (`src/e8_label_audit.py`, `src/e8_gradcam.py`), unit tests (`tests/test_e8_label_audit.py`), and initial draft text. All reported statistics, model-prediction verification checks, Grad-CAM figures, and CSV invariants were executed and verified directly against the repository data and saved E1 `.keras` models by M5 (Rabe).
