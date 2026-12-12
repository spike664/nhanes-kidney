# Final evaluation

Written by `python src/evaluate.py`. Scored on 2017-2020, 2021-2023: 12,974 adults, 18.2% with the CKD proxy. That rate is also the PR-AUC of random guessing. The main model, the calibration rule and the cut-off rule were fixed before these data were used.

The CKD proxy is a single-visit finding, not a diagnosis. These results describe a learning project, not a medical tool.

## Models

95% intervals in brackets.

| Model | PR-AUC | ROC-AUC | Recall at 90% specificity | Recall at 40% precision | ROC-AUC, low eGFR | ROC-AUC, albuminuria only | Brier | Calibration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM, Set A | 0.590 (0.571 to 0.611) | 0.828 (0.819 to 0.837) | 53.8% | 76.8% | 0.905 | 0.770 | 0.109 | platt |
| LightGBM, Set B (with BUN) | 0.625 (0.607 to 0.646) | 0.836 (0.827 to 0.845) | 57.1% | 77.5% | 0.928 | 0.766 | 0.104 | platt |
| Logistic, Set A | 0.562 (0.543 to 0.584) | 0.812 (0.802 to 0.821) | 51.2% | 72.7% | 0.898 | 0.746 | 0.112 | platt |
| Logistic, Set B (with BUN) | 0.588 (0.570 to 0.609) | 0.819 (0.809 to 0.828) | 54.1% | 73.8% | 0.912 | 0.748 | 0.109 | platt |
| Age and sex only | 0.372 (0.354 to 0.391) | 0.727 (0.716 to 0.737) | 34.1% | 41.6% | 0.852 | 0.632 | 0.133 | isotonic |

LightGBM on Set A gains +0.028 PR-AUC over logistic regression (+0.018 to +0.038) and +0.218 over age and sex alone (+0.202 to +0.234). Adding BUN is worth a further +0.035 (+0.026 to +0.045).

![ROC and precision-recall curves](figures/eval_curves.png)

Everything below is for LightGBM on Set A.

## At the chosen cut-off

The cut-off is a predicted risk of 30.4%, chosen to give 90% specificity on the validation cycle.

|  | Flagged | Not flagged |
| --- | --- | --- |
| CKD proxy | 1301 | 1065 |
| No CKD proxy | 1105 | 9503 |

Sensitivity 55.0%, specificity 89.6%, precision 54.1%, negative predictive value 89.9%.

## Calibration

Observed over expected cases: 1.07 (1 is ideal, above 1 means risk is underestimated). Slope 1.00 (1 is ideal). Brier score 0.109, against 0.149 for giving everyone the average risk.

![Calibration](figures/eval_calibration.png)

## Choosing a cut-off

| Cut-off (predicted risk) | Flagged | Sensitivity | Specificity | Precision | Tests per case found |
| --- | --- | --- | --- | --- | --- |
| 5% | 68.7% | 94.1% | 37.0% | 25.0% | 4.0 |
| 10% | 44.4% | 83.6% | 64.3% | 34.3% | 2.9 |
| 15% | 33.5% | 75.0% | 75.8% | 40.9% | 2.4 |
| 20% | 27.2% | 68.2% | 82.0% | 45.8% | 2.2 |
| 30% | 18.8% | 55.4% | 89.4% | 53.9% | 1.9 |
| 30.4% (chosen) | 18.5% | 55.0% | 89.6% | 54.1% | 1.8 |
| 40% | 13.0% | 44.5% | 94.1% | 62.5% | 1.6 |

A blood and urine kidney test is cheap and low risk, so a screening tool can accept more false alarms than the chosen cut-off does. The decision curve shows how the model compares with testing everyone or no one.

![Decision curve](figures/eval_decision_curve.png)

## Subgroups

| Group | Adults | CKD proxy rate | Mean predicted | ROC-AUC | Flagged | Sensitivity | Specificity | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20-39 | 3599 | 6.4% | 5.7% | 0.723 (0.685 to 0.761) | 1.2% | 8.7% | 99.3% | 46.5% |
| 40-59 | 4150 | 12.9% | 11.9% | 0.776 (0.753 to 0.799) | 9.0% | 33.0% | 94.5% | 47.3% |
| 60-69 | 2796 | 22.4% | 20.0% | 0.797 (0.778 to 0.819) | 21.7% | 53.6% | 87.4% | 55.1% |
| 70+ | 2429 | 40.1% | 39.0% | 0.776 (0.758 to 0.796) | 56.9% | 79.0% | 57.9% | 55.7% |
| Men | 6151 | 19.0% | 17.3% | 0.849 (0.837 to 0.861) | 20.1% | 58.9% | 88.9% | 55.5% |
| Women | 6823 | 17.6% | 16.8% | 0.805 (0.790 to 0.820) | 17.1% | 51.2% | 90.1% | 52.6% |
| Mexican American | 1287 | 15.2% | 13.6% | 0.812 (0.773 to 0.843) | 12.4% | 42.3% | 93.0% | 52.2% |
| Non-Hispanic Black | 2546 | 23.0% | 21.0% | 0.821 (0.802 to 0.842) | 24.2% | 59.9% | 86.5% | 57.0% |
| Non-Hispanic White | 5887 | 18.3% | 17.2% | 0.832 (0.819 to 0.847) | 19.5% | 57.2% | 89.0% | 53.7% |
| Other Hispanic | 1354 | 14.5% | 15.3% | 0.816 (0.781 to 0.845) | 15.4% | 50.0% | 90.5% | 47.1% |
| Other, incl. Asian | 1900 | 16.5% | 14.6% | 0.828 (0.802 to 0.853) | 14.6% | 49.2% | 92.2% | 55.6% |
| 2017-2020 | 7667 | 18.4% | 17.8% | 0.827 (0.814 to 0.839) | 19.7% | 56.7% | 88.6% | 52.9% |
| 2021-2023 | 5307 | 18.0% | 15.9% | 0.829 (0.812 to 0.844) | 16.8% | 52.5% | 91.0% | 56.0% |

Groups where sensitivity or specificity is at least 10 points away from the overall figure:

- **20-39:** sensitivity 8.7% against 55.0% overall, specificity 99.3% against 89.6%
- **40-59:** sensitivity 33.0% against 55.0% overall, specificity 94.5% against 89.6%
- **70+:** sensitivity 79.0% against 55.0% overall, specificity 57.9% against 89.6%
- **Mexican American:** sensitivity 42.3% against 55.0% overall, specificity 93.0% against 89.6%

![Subgroups](figures/eval_subgroups.png)

## Error analysis

Share of cases found, by type and severity:

| Case type | Cases | Found | Sensitivity | 95% interval |
| --- | --- | --- | --- | --- |
| Albuminuria only, UACR 30-300 | 1183 | 464 | 39.2% | 36.5% to 42.0% |
| Albuminuria only, UACR above 300 | 162 | 101 | 62.3% | 54.7% to 69.4% |
| Low eGFR only | 633 | 402 | 63.5% | 59.7% to 67.2% |
| Low eGFR and albuminuria | 388 | 334 | 86.1% | 82.3% to 89.2% |
| eGFR 45-59 | 690 | 441 | 63.9% | 60.3% to 67.4% |
| eGFR 30-44 | 223 | 194 | 87.0% | 81.9% to 90.8% |
| eGFR below 30 | 108 | 101 | 93.5% | 87.2% to 96.8% |

![Severity](figures/eval_severity.png)

Found and missed cases compared. Medians, or percentages for yes/no items:

| Measure | Found | Missed | No CKD proxy |
| --- | --- | --- | --- |
| Age | 73.0 | 58.0 | 51.0 |
| Systolic BP | 139.0 | 123.7 | 120.0 |
| HbA1c | 6.3 | 5.6 | 5.5 |
| Uric acid | 6.0 | 5.2 | 5.0 |
| Hemoglobin | 13.3 | 14.0 | 14.1 |
| BMI | 30.0 | 29.5 | 28.4 |
| Diabetes | 56.6% | 21.1% | 12.9% |
| Diagnosed hypertension | 82.1% | 43.3% | 32.3% |
| Women | 47.2% | 54.9% | 53.0% |
| eGFR | 57 | 94 | 100 |
| UACR | 51 | 46 | 7 |
| Albuminuria only | 43.4% | 73.2% | 0.0% |
