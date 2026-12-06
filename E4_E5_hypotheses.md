# E4 and E5: hypotheses and decision rule

Written before running RGB+NIR, RGB+NIR+SWIR and standardise.
Already seen: RGB + fixed stretch, 5 seeds, val macro-F1 0.870 (sd 0.051).
This arm is the reference for every comparison.

## Primary metric

Macro-F1 on the validation set, mean over 5 seeds. Per-class F1 is
exploratory only (10 classes x several comparisons).

## E4: which bands

H1. RGB+NIR scores higher than RGB, mostly on the vegetation classes
(Forest, HerbaceousVegetation, Pasture, PermanentCrop, AnnualCrop),
because near-infrared separates types of plant cover.
H2. Adding SWIR (B11, B12) gives a further small gain over RGB+NIR,
possibly on PermanentCrop and HerbaceousVegetation. We are less sure
of this one and it may show no gain.
H3. On the Philippine tiles, the gain from extra bands is smaller than on
EuroSAT, because of the processing-level difference (EuroSAT has no
atmospheric correction) and the 20 m bands being resampled.
(Needs the target tiles.)

## E5: normalisation

H4. On EuroSAT, standardisation and fixed stretch give about the same
macro-F1, because batch normalisation in the model absorbs per-band
scaling.
H5. On the Philippine tiles, histogram matching gives a higher macro-F1
than the fixed stretch, because it reduces the brightness and colour
difference between the two domains. (Needs the target tiles.)

## Decision rule

A difference counts as supported only if (a) the 95% block-bootstrap
interval of the difference excludes zero AND (b) the difference is larger
than the larger seed sd of the two arms. Otherwise we report "no
difference shown". Seed scores are reported alongside the mean, since
the RGB seeds fall into two groups (about 0.91 and 0.82).
