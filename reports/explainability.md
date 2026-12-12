# What drives the model

Written by `python src/explain.py`. SHAP values for LightGBM on Set A, over the 5,014 adults of the validation cycle. They show what the model relies on. They do not show what causes kidney disease.

## Strongest features

Direction is the rank correlation between a feature and its effect: near +1, higher values raise the predicted risk.

| Feature | Share of importance | Direction |
| --- | --- | --- |
| Age | 10.9% | +0.93 |
| Uric acid | 6.9% | +0.93 |
| Systolic BP | 4.6% | +0.77 |
| BP medication | 4.5% | +0.78 |
| Diabetes | 4.3% | +0.66 |
| Globulin | 3.9% | +0.95 |
| RDW | 3.7% | +0.95 |
| Diagnosed hypertension | 3.3% | +0.83 |
| ALT | 3.1% | -0.95 |
| Pulse pressure | 3.0% | +0.89 |
| Lymphocytes % | 2.7% | -0.97 |
| LDH | 2.4% | +0.87 |
| Waist-to-height ratio | 2.4% | +0.71 |
| Glucose | 2.2% | +0.58 |
| HbA1c | 2.2% | +0.75 |

![SHAP summary](figures/shap_summary.png)

## By topic

Related features share credit between them, so the topic totals are easier to interpret than single features.

| Topic | Share of importance |
| --- | --- |
| Blood pressure | 17.7% |
| Age | 15.4% |
| Diabetes and glucose | 12.2% |
| Uric acid | 9.7% |
| Blood count | 9.2% |
| Blood proteins | 5.9% |
| Liver and enzymes | 5.4% |
| Body size | 5.3% |
| Electrolytes and minerals | 4.8% |
| Heart disease and stroke | 3.4% |
| Sex | 2.9% |
| Cholesterol | 2.7% |
| Income and education | 2.7% |
| Smoking and alcohol | 1.8% |
| Race/ethnicity | 0.8% |

## How the risk changes

![SHAP dependence](figures/shap_dependence.png)

## Three individual predictions

Each is the person at the median predicted risk of their group. The model never sees eGFR or UACR.

| Person | Predicted risk | eGFR | UACR | CKD proxy |
| --- | --- | --- | --- | --- |
| Correctly flagged | 60% | 103 | 45 | yes |
| Missed case | 13% | 90 | 77 | yes |
| False alarm | 42% | 73 | 10 | no |

![Individual explanations](figures/shap_individuals.png)

## Does this make sense?

**Expected.** Age, blood pressure, diabetes and uric acid lead, and all push in the known direction. No single feature dominates. If a label input had leaked in, we would expect one to.

**Partly kidney markers.** The kidneys clear uric acid and phosphorus, so both rise when kidney function falls. They are not kidney tests and are not part of the label, but some of their signal is an effect of low eGFR, not an early warning of it.

**Less obvious.** Higher globulin and RDW and a lower lymphocyte share are general signs of inflammation or chronic illness. Low ALT is common in older and frail people. These are plausible as markers, not as causes.

**Watch.** RDW is measured differently across NHANES cycles, with no correction available, and it ranks among the top features. Its effect is checked in the ablations.

**Race/ethnicity** carries little weight, so the model may not need it. The ablations test this too.
