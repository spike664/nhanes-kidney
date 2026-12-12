# Robustness and ablations

Written by `python src/ablation.py`. LightGBM, 5 seeds, 5 folds each. Uses the training and validation cycles only, so the test result stays a one-time check. Variants keep the settings tuned for the full set.

## Removing inputs

| Variant | Features | CV PR-AUC | Change | Range over seeds | Folds better | Validation PR-AUC | Validation change (95% interval) | ROC-AUC, low eGFR | ROC-AUC, albuminuria only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Set A (reference) | 62 | 0.607 |  |  |  | 0.599 |  | 0.922 | 0.775 |
| Set B (adds BUN) | 63 | 0.637 | +0.0297 | +0.0279 to +0.0316 | 25 of 25 | 0.638 | +0.037 (+0.023 to +0.050) | 0.946 | 0.776 |
| Without race/ethnicity | 57 | 0.606 | -0.0009 | -0.0027 to +0.0013 | 8 of 25 | 0.599 | -0.001 (-0.004 to +0.002) | 0.922 | 0.775 |
| Without questionnaire answers | 46 | 0.598 | -0.0088 | -0.0106 to -0.0063 | 2 of 25 | 0.594 | -0.005 (-0.012 to +0.002) | 0.919 | 0.774 |
| Without blood tests | 29 | 0.520 | -0.0866 | -0.0878 to -0.0858 | 0 of 25 | 0.495 | -0.106 (-0.126 to -0.084) | 0.892 | 0.737 |
| Without uric acid and phosphorus | 60 | 0.578 | -0.0286 | -0.0311 to -0.0250 | 0 of 25 | 0.571 | -0.028 (-0.039 to -0.015) | 0.909 | 0.771 |
| Without RDW | 61 | 0.606 | -0.0009 | -0.0036 to +0.0022 | 10 of 25 | 0.598 | -0.001 (-0.005 to +0.002) | 0.920 | 0.775 |
| Without drifting labs | 55 | 0.601 | -0.0056 | -0.0076 to -0.0036 | 2 of 25 | 0.596 | -0.004 (-0.009 to +0.001) | 0.919 | 0.774 |
| Without bicarbonate | 61 | 0.604 | -0.0029 | -0.0042 to -0.0019 | 6 of 25 | 0.598 | -0.001 (-0.005 to +0.003) | 0.922 | 0.775 |
| Without LDH | 61 | 0.605 | -0.0022 | -0.0037 to -0.0016 | 8 of 25 | 0.602 | +0.003 (-0.001 to +0.007) | 0.923 | 0.775 |

Change is the average difference in PR-AUC from Set A on the same folds. Validation changes compare predictions averaged over seeds.

## Stability of Set A over 5 seeds

| Measure | Mean | SD | Min | Max |
| --- | --- | --- | --- | --- |
| PR-AUC, cross-validation | 0.6069 | 0.0019 | 0.6051 | 0.6100 |
| PR-AUC, validation | 0.5992 | 0.0017 | 0.5968 | 0.6006 |
| ROC-AUC, validation | 0.8363 | 0.0005 | 0.8355 | 0.8369 |

## Sensitivity by race/ethnicity, with and without the race inputs

Out-of-fold predictions on the training cycles, one shared cut-off at 90% specificity.

| Group | Set A (reference) | Without race/ethnicity |
| --- | --- | --- |
| Mexican American | 48.0% | 48.1% |
| Non-Hispanic Black | 62.3% | 61.3% |
| Non-Hispanic White | 61.3% | 61.6% |
| Other Hispanic | 45.9% | 45.8% |
| Other, incl. Asian | 45.9% | 46.8% |

## What we take from this

- **Race/ethnicity is not needed.** Removing it changes PR-AUC by less than the seed-to-seed spread, and sensitivity per group moves by one point or less. The gaps between groups are therefore not caused by the race inputs, and dropping them does not close the gaps either.
- **Blood tests carry real information.** Without them PR-AUC falls from 0.61 to 0.52 in cross-validation. That is still well above age and sex alone (0.42), so a questionnaire, a tape measure and a blood pressure cuff already go some way.
- **Questionnaire answers add little** once the measurements are there (about 0.01).
- **Uric acid and phosphorus matter** (about 0.03, similar to what BUN adds). Both are cleared by the kidneys, so part of the performance of Set A comes from indirect kidney signals. Without them the model still reaches 0.58.
- **BUN adds 0.03**, all of it for low eGFR and none for albuminuria.
- **Labs that drift between cycles can stay.** Removing them does not improve the validation cycle, and it costs a little in cross-validation. The same goes for bicarbonate, RDW and LDH one at a time. The drift in 2017-2023 is larger than in the validation cycle, so this check cannot rule out a cost there.
- **Training is stable.** Five seeds give a standard deviation of about 0.002 in PR-AUC.

The main model stays as it was when the test set was opened. A version without race/ethnicity would be the better choice for any future work.
