# Who might need a kidney test?

A model that screens adults for probable chronic kidney disease (CKD) **without using a kidney test as an input**. It uses routine labs, blood pressure, body measurements and health questions from NHANES, the US national health survey.

> **This is a learning and portfolio project, not a diagnostic tool.** It has not been clinically validated. Do not use it to make health decisions.

## Results

Tested once on 12,974 adults from the latest survey cycles (2017-2023), after training on 2005-2014. 18.2% of them have the CKD proxy, so random guessing scores a PR-AUC of 0.182.

| Model | PR-AUC (95% interval) | ROC-AUC |
| --- | --- | --- |
| Age and sex only | 0.372 (0.354 to 0.391) | 0.727 |
| Logistic regression | 0.562 (0.543 to 0.584) | 0.812 |
| **LightGBM (main model)** | **0.590 (0.571 to 0.611)** | **0.828** |
| LightGBM with BUN added | 0.625 (0.607 to 0.646) | 0.836 |

At its chosen cut-off the main model flags 18.5% of adults, with 55.0% sensitivity, 89.6% specificity and 54.1% precision.

- **It is good at finding serious cases.** It flags 94% of people with eGFR below 30 and 87% of those at 30-44.
- **It misses 45% of cases.** Most of them (73%) have raised urine albumin as their only finding, which leaves few traces in routine labs.
- **It works poorly under 40**, where it finds only 9% of cases.

![ROC and precision-recall curves](reports/figures/eval_curves.png)

## Why this framing

Kidney function (eGFR) is calculated from blood creatinine. A model that is given creatinine only relearns that formula. Predicting kidney problems from *other* routine data answers a more useful question: who should be sent for a kidney test?

## Data

Eight NHANES cycles, 2005 to 2023: 88,429 participants, 120 public files from the CDC. The study cohort is 42,759 non-pregnant adults aged 20 and over with creatinine and urine albumin results.

| Step | Dropped | Remaining |
| --- | --- | --- |
| All participants | | 88,429 |
| Under 20 years old | 37,208 | 51,221 |
| Interview only, no exam | 3,693 | 47,528 |
| Pregnant | 770 | 46,758 |
| No serum creatinine | 3,313 | 43,445 |
| No urine albumin or creatinine | 686 | 42,759 |

The lab changed instruments several times over these years. We apply the correction equations from the CDC documentation, so a change of machine does not look like a change in health. See [data validation](reports/data_validation.md).

## Label

```
CKD proxy = eGFR below 60 (CKD-EPI 2021, race-free)  or  urine albumin-to-creatinine ratio of 30 mg/g or more
```

We call it a **proxy** because a clinical diagnosis needs the finding to last at least three months, and NHANES sees each person once.

## Keeping the label out of the inputs

- Creatinine, eGFR, the urine tests and the "weak or failing kidneys" question are never inputs. Osmolality is left out too, because NHANES calculates it from BUN (blood urea nitrogen).
- BUN follows kidney function closely, so it is kept apart: Set A (the main model) leaves it out, Set B adds it.
- Features are chosen by name from a fixed list, and [an automated test](tests/test_no_leakage.py) fails if a forbidden column, or something derived from one, gets in.

**"No kidney test" does not mean "no kidney signal".** The kidneys clear uric acid and phosphorus, so both rise when kidney function falls. Without those two, cross-validated PR-AUC drops from 0.607 to 0.578.

## Method

1. **Split by time.** Train on 2005-2014 (24,771 adults), validate on 2015-2016 (5,014), test on 2017-2023 (12,974). This is closer to real use than a random split.
2. **Features.** 62 inputs, including pulse pressure, waist-to-height ratio and non-HDL cholesterol. Imputation and scaling are fitted on training data only.
3. **Models.** Logistic regression, XGBoost and LightGBM. Settings were chosen by random search with 5-fold cross-validation on the training cycles, keeping each survey location in one fold.
4. **Calibration and cut-off.** Set on the validation cycle, then frozen before the test data were used.
5. **Robustness.** Ablations with 5 random seeds each.

## What drives the predictions

Blood pressure (18% of importance), age (15%), diabetes and glucose (12%) and uric acid (10%) lead. These are patterns in the data, not causes. See [explainability](reports/explainability.md).

![SHAP summary](reports/figures/shap_summary.png)

## What happens when inputs are removed

Cross-validated PR-AUC on the training cycles, averaged over 5 seeds:

| Version | PR-AUC | Change |
| --- | --- | --- |
| **Set A (main model)** | **0.607** | |
| With BUN (Set B) | 0.637 | +0.030 |
| Without race/ethnicity | 0.606 | -0.001 |
| Without questionnaire answers | 0.598 | -0.009 |
| Without uric acid and phosphorus | 0.578 | -0.029 |
| Without any blood tests | 0.520 | -0.087 |

Race/ethnicity adds almost nothing, and removing it does not close the gaps between groups. We would leave it out of any future version. Details are in [ablations](reports/ablations.md).

## Demo app

Enter routine values and get an estimated risk with an explanation. Blood tests are optional, and the app does not ask for race/ethnicity.

![Demo app result](reports/figures/app_result.png)

To run it on your own machine, you only need the app's own packages, not the data:

```bash
pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

With fewer answers the estimate is weaker. On the validation cycle, PR-AUC is 0.599 with every field filled in, 0.567 with common blood tests only and 0.489 with none. See [app check](reports/app_check.md).

## Model card

**Intended use.** Learning, and showing how to build and honestly evaluate a health screening model.

**Out of scope.** Diagnosis, treatment or triage of real patients. Children, pregnancy, people already known to have kidney disease, and populations outside the US.

**Model.** LightGBM on 62 inputs, with Platt calibration. The cut-off is a predicted risk of 30.4%, set to give 90% specificity on the validation cycle.

**Calibration.** On the test cycles, risks are about 7% too low overall (observed over expected 1.07, slope 1.00).

**Performance by group** on the test cycles, at the one shared cut-off:

| Group | Adults | CKD proxy rate | ROC-AUC | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| Age 20-39 | 3,599 | 6.4% | 0.723 | 8.7% | 99.3% |
| Age 40-59 | 4,150 | 12.9% | 0.776 | 33.0% | 94.5% |
| Age 60-69 | 2,796 | 22.4% | 0.797 | 53.6% | 87.4% |
| Age 70+ | 2,429 | 40.1% | 0.776 | 79.0% | 57.9% |
| Men | 6,151 | 19.0% | 0.849 | 58.9% | 88.9% |
| Women | 6,823 | 17.6% | 0.805 | 51.2% | 90.1% |
| Mexican American | 1,287 | 15.2% | 0.812 | 42.3% | 93.0% |
| Non-Hispanic Black | 2,546 | 23.0% | 0.821 | 59.9% | 86.5% |
| Non-Hispanic White | 5,887 | 18.3% | 0.832 | 57.2% | 89.0% |
| Other Hispanic | 1,354 | 14.5% | 0.816 | 50.0% | 90.5% |
| Other, including Asian | 1,900 | 16.5% | 0.828 | 49.2% | 92.2% |

The same cut-off finds far fewer cases in younger adults, and fewer in Mexican American adults and in women. Anyone building on this would need to address that first.

**Choice of cut-off.** Kidney tests are cheap and low risk, so a real screening tool would probably accept more false alarms. At a 10% cut-off the model finds 84% of cases by sending 44% of adults for a test. The headline result keeps the cut-off that was fixed in advance. See [evaluation](reports/evaluation.md).

## Limitations

- **One visit per person.** The label is a proxy, not a confirmed diagnosis.
- **US survey data only.** Results may not carry over to other populations.
- **Survey weights are not used in training or scoring**, so the metrics describe the survey sample, not the US population.
- **Not clinically validated**, and not compared with published risk scores.
- **Measurement changes.** Blood pressure devices changed in 2017, and a few labs drift with no official correction. One creatinine correction, for 2021-2023, relies on our own reading of the CDC notes.
- **People without urine results are dropped.** They have low eGFR more often than the rest, so the sickest people may be slightly under-represented.
- **Age is capped at 80** in the public data.
- **The app's simplified versions** were checked on the validation cycle only.

## Reproduce it

Python 3.12. Raw data, the processed tables and the trained models are not in the repo. The steps below rebuild them. The one exception is `app/model/`, a text copy of the main model for the demo app.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt

python download_nhanes.py         # about 200 MB from the CDC
python src/check_raw.py           # file integrity
python src/validate_raw.py        # units, ranges, lab method changes
python src/build_dataset.py       # merge the files
python src/labels.py              # cohort and CKD proxy
python src/split.py               # time-based split
python src/train_baseline.py
python src/train_gbm.py           # about 40 minutes
python src/evaluate.py            # held-out test cycles
python src/explain.py
python src/ablation.py            # about 20 minutes
python src/risk_score.py          # about 3 minutes, writes app/model/

python -m pytest
python -m streamlit run app/app.py
```

The seed is fixed at 42. The addresses and checksums of the files we used are in [reports/raw_manifest.csv](reports/raw_manifest.csv), in case the CDC revises one.

## Repo layout

| Path | What is in it |
| --- | --- |
| `download_nhanes.py`, `config.yaml` | Data download, and the settings every script shares |
| `src/` | The pipeline, one script per step |
| `app/` | Streamlit demo, its package list and its model files (no survey records) |
| `packages.txt` | System library the hosted app needs |
| `notebooks/01_eda.ipynb` | Exploratory analysis |
| `reports/` | Written reports, metrics and figures |
| `tests/` | Unit tests, including the leakage test |

## Sources

- National Center for Health Statistics, [National Health and Nutrition Examination Survey](https://wwwn.cdc.gov/nchs/nhanes/), 2005 to 2023.
- Inker LA et al. New creatinine- and cystatin C-based equations to estimate GFR without race. *N Engl J Med* 2021;385:1737-1749. (CKD-EPI 2021)

## License

The code is under the [MIT License](LICENSE). The NHANES data come from the CDC and are not covered by it.
