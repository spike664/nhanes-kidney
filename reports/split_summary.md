# Split summary

Written by `python src/split.py`.

## Class balance

| Split | Cycles | Adults | CKD proxy | Rate | Median age |
| --- | --- | --- | --- | --- | --- |
| train | 2005-2014 | 24771 | 4320 | 17.4% | 49 |
| validation | 2015-2016 | 5014 | 847 | 16.9% | 49 |
| test | 2017-2023 | 12974 | 2366 | 18.2% | 54 |

The model trains on the past and is tested on later cycles. The test set is used once, at the end.

## Cross-validation folds (training cycles)

| Fold | Adults | Rate |
| --- | --- | --- |
| Fold 1 | 4909 | 17.6% |
| Fold 2 | 4957 | 17.4% |
| Fold 3 | 5010 | 17.2% |
| Fold 4 | 4962 | 17.1% |
| Fold 5 | 4933 | 17.8% |

Stratified by label, with each survey location kept in a single fold.

## Implausible values set to missing

| Column | train | validation | test |
| --- | --- | --- | --- |
| diastolic_bp | 5 | 0 | 0 |
| LBXGH | 1 | 0 | 1 |
| drinks_per_day | 13 | 0 | 0 |
| LBXMC | 7 | 0 | 0 |

## Features

Set A has 62 features. Set B has 63: Set A plus BUN.
