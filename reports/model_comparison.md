# Model comparison

Written by `python src/train_gbm.py`. Trained on 2005-2014. Except for the first column, scores are on the validation cycle (2015-2016), where 16.9% have the CKD proxy. That is also the PR-AUC of random guessing.

| Model | PR-AUC (CV on train) | PR-AUC | ROC-AUC | Recall at 90% specificity | Recall at 40% precision | ROC-AUC, low eGFR | ROC-AUC, albuminuria only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Age and sex only | 0.418 | 0.384 | 0.743 | 0.371 | 0.473 | 0.87 | 0.65 |
| Logistic, Set A | 0.567 | 0.571 | 0.823 | 0.54 | 0.71 | 0.916 | 0.755 |
| Logistic, Set B | 0.592 | 0.595 | 0.828 | 0.556 | 0.717 | 0.93 | 0.753 |
| XGBoost, Set A | 0.606 | 0.596 | 0.835 | 0.579 | 0.737 | 0.92 | 0.773 |
| LightGBM, Set A | 0.607 | 0.598 | 0.837 | 0.569 | 0.751 | 0.922 | 0.774 |
| XGBoost, Set B | 0.635 | 0.63 | 0.843 | 0.594 | 0.758 | 0.942 | 0.772 |
| LightGBM, Set B | 0.635 | 0.637 | 0.847 | 0.594 | 0.764 | 0.945 | 0.775 |

The boosted models use the validation cycle to choose the number of trees, and the best of 40 settings per algorithm was chosen by cross-validation. Both make their scores slightly optimistic.

PR-AUC gain over logistic regression on the same features, with a paired 95% interval:

- xgboost_a: +0.024 (+0.008 to +0.039)
- lightgbm_a: +0.027 (+0.010 to +0.041)
- xgboost_b: +0.034 (+0.018 to +0.049)
- lightgbm_b: +0.042 (+0.025 to +0.056)

Selected by cross-validation: lightgbm for Set A, lightgbm for Set B.
