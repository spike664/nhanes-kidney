# Demo app check

Written by `python src/risk_score.py`. The app uses the main model but asks for fewer inputs, fills blanks with typical values for the person's age group and sex, and does not ask for race/ethnicity. This table shows what that costs on the validation cycle, where 16.9% have the CKD proxy.

| Version | PR-AUC | ROC-AUC | Observed over expected, before | Observed over expected, after | Slope, after |
| --- | --- | --- | --- | --- | --- |
| Main model, all inputs and race | 0.598 | 0.837 | 1.00 | 1.00 | 1.00 |
| App, every field filled in | 0.599 | 0.838 | 1.01 | 1.00 | 1.00 |
| App, common labs only | 0.567 | 0.823 | 1.34 | 1.00 | 1.00 |
| App, no lab results | 0.489 | 0.792 | 1.77 | 1.00 | 1.00 |

Observed over expected above 1 means the risks are too low. Filling in blanks causes exactly that, so the app recalibrates for the set of fields that were filled in. The "after" columns are cross-validated.

The app does this with one formula fitted on 1,500 random combinations of blood tests. On 300 combinations held out from the fit, its risks differ from an exact recalibration by 0.1 percentage points on average and 1.7 at most.
