# Data validation report

Written by `python src/validate_raw.py`. Checks the raw NHANES files before any labels are built. "CKD proxy" means eGFR < 60 or UACR >= 30 from a single visit, not a clinical diagnosis.

## Summary

**Automatic checks:** no unresolved problems.

- All 8 cycles are usable. None had to be excluded.
- Lab method changes affect all three label inputs. The CDC corrections change 160 of 42,759 labels and move the overall CKD proxy rate from 17.7% to 17.6%.
- Several liver enzymes and other features shift by 5 to 20% in 2017, when the lab changed instruments. Left alone, this would look like a real difference between the training and test cycles.
- Serum osmolality is calculated from BUN, so it must stay out of feature Set A.

## 1. Schema

Columns that are not identical in every cycle. A cell shows the name used in that cycle.

| Column | 2005-2006 | 2007-2008 | 2009-2010 | 2011-2012 | 2013-2014 | 2015-2016 | 2017-2020 | 2021-2023 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEMO.WTMEC2YR | ok | ok | ok | ok | ok | ok | WTMECPRP | ok |
| TRIGLY.LBXTR | ok | ok | ok | ok | ok | ok | ok | LBXTLG |
| BPQ.BPQ050A | ok | ok | ok | ok | ok | ok | ok | BPQ150 |
| BPQ.BPQ100D | ok | ok | ok | ok | ok | ok | ok | BPQ101D |
| Blood pressure | BPX | BPX | BPX | BPX | BPX | BPX | BPXO | BPXO |

The other 32 expected columns are present under the same name everywhere.

- `RIDRETH3` (separate Asian category) exists only from 2011-2012, so `RIDRETH1` is the one to use.
- `LBXTLG` is triglycerides by a new method (not glycerol blanked), not only a new name.
- `DIQ050` (insulin) was asked of everyone up to 2015-2016, but from 2017 mostly of people with diabetes, so a blank there often means "not asked".
- `BPQ101D` was asked of everyone in 2021-2023, while `BPQ100D` follows skip questions in earlier cycles.
- `ALQ101` ("12 drinks in a year", up to 2015-2016) and `ALQ111` ("ever had a drink", from 2017) are different questions and are not combined. Only `ALQ130`, drinks per drinking day, is used.

## 2. Row counts

| Cycle | Participants | Examined | Interview only | Adults 20+ | Expected range | Check |
| --- | --- | --- | --- | --- | --- | --- |
| 2005-2006 | 10348 | 9950 | 398 | 4979 | 8000 to 12500 | ok |
| 2007-2008 | 10149 | 9762 | 387 | 5935 | 8000 to 12500 | ok |
| 2009-2010 | 10537 | 10253 | 284 | 6218 | 8000 to 12500 | ok |
| 2011-2012 | 9756 | 9338 | 418 | 5560 | 8000 to 12500 | ok |
| 2013-2014 | 10175 | 9813 | 362 | 5769 | 8000 to 12500 | ok |
| 2015-2016 | 9971 | 9544 | 427 | 5719 | 8000 to 12500 | ok |
| 2017-2020 | 15560 | 14300 | 1260 | 9232 | 14000 to 16500 | ok |
| 2021-2023 | 11933 | 8860 | 3073 | 7809 | 8000 to 12500 | ok |

Total: 88,429 participants, 51,221 of them aged 20 or over. `SEQN` is unique across all cycles.

## 3. Join coverage

Share of examined adults (20+) with each value after joining on `SEQN`. No join added rows.

| Column | 2005-2006 | 2007-2008 | 2009-2010 | 2011-2012 | 2013-2014 | 2015-2016 | 2017-2020 | 2021-2023 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LBXSCR | 93.5% | 93.1% | 93.8% | 91.9% | 95.3% | 94.0% | 92.3% | 89.8% |
| LBXSBU | 93.5% | 93.1% | 93.8% | 91.9% | 95.3% | 94.0% | 92.2% | 89.8% |
| LBXSUA | 93.5% | 93.1% | 93.8% | 91.9% | 95.3% | 94.0% | 92.2% | 89.8% |
| LBXSGL | 93.5% | 93.1% | 93.8% | 91.9% | 95.3% | 94.1% | 92.2% | 90.2% |
| URXUMA | 97.0% | 96.8% | 97.9% | 97.7% | 97.9% | 97.7% | 97.4% | 97.5% |
| URXUCR | 97.0% | 96.8% | 97.9% | 97.7% | 97.9% | 97.7% | 97.4% | 97.5% |
| LBXGH | 94.4% | 93.8% | 94.9% | 94.4% | 96.5% | 95.0% | 94.6% | 95.1% |
| LBXHGB | 94.4% | 93.9% | 94.9% | 94.7% | 96.5% | 94.7% | 95.1% | 95.1% |
| LBXTC | 93.9% | 93.4% | 94.0% | 92.4% | 95.6% | 94.2% | 92.7% | 90.7% |
| LBDHDD | 93.9% | 93.4% | 94.0% | 92.4% | 95.6% | 94.2% | 92.7% | 90.7% |
| BMXBMI | 98.1% | 98.2% | 98.9% | 98.5% | 98.8% | 98.8% | 98.1% | 98.4% |

## 4. Ranges and units

All ages, all cycles. Nothing is changed here.

| Variable | Allowed | Min | Max | Below | Above | Values |
| --- | --- | --- | --- | --- | --- | --- |
| RIDAGEYR | 0 to 80 | 0.0 | 85.0 | 0 | 348 | 88429 |
| LBXSCR | 0.2 to 15 | 0.14 | 17.8 | 2 | 5 | 54255 |
| URXUCR | 5 to 500 | 3.0 | 873.0 | 15 | 133 | 68751 |
| URXUMA | 0.1 to 10000 | 0.01 | 24440.0 | 488 | 8 | 68750 |
| LBXGH | 3 to 18 | 2.0 | 17.8 | 2 | 0 | 55416 |
| LBXHGB | 5 to 21 | 5.4 | 19.9 | 0 | 0 | 69829 |
| BMXBMI | 10 to 80 | 11.1 | 130.21 | 0 | 11 | 75243 |
| SYSTOLIC | 60 to 260 | 50.0 | 270.0 | 9 | 1 | 183365 |
| DIASTOLIC | 20 to 160 | 0.0 | 151.0 | 1686 | 0 | 183365 |

- **Diastolic pressure:** 1,581 readings are exactly 0, all in the older `BPX` files. These are not usable pressures.
- **Age top-code:** 2005-2006: 85, 2007-2008: 80, 2009-2010: 80, 2011-2012: 80, 2013-2014: 80, 2015-2016: 80, 2017-2020: 80, 2021-2023: 80.
- Creatinine above 15 and very high urine albumin are possible in advanced kidney disease, so those values are kept.

Adult medians per cycle, to catch unit changes (a 10x or 88.4x jump would mean mg/dL against umol/L):

| Variable | 2005-2006 | 2007-2008 | 2009-2010 | 2011-2012 | 2013-2014 | 2015-2016 | 2017-2020 | 2021-2023 | Max/min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LBXSCR | 0.9 | 0.82 | 0.85 | 0.85 | 0.85 | 0.83 | 0.84 | 0.85 | 1.1 |
| LBXSBU | 12.0 | 12.0 | 12.0 | 12.0 | 12.0 | 14.0 | 14.0 | 14.0 | 1.17 |
| LBXSUA | 5.2 | 5.4 | 5.4 | 5.3 | 5.3 | 5.3 | 5.3 | 5.1 | 1.06 |
| LBXSGL | 92.0 | 93.0 | 92.0 | 93.0 | 95.0 | 94.0 | 93.0 | 95.0 | 1.03 |
| URXUMA | 8.3 | 8.5 | 7.3 | 7.8 | 8.1 | 8.8 | 9.2 | 9.4 | 1.29 |
| URXUCR | 118.0 | 110.0 | 109.0 | 109.0 | 105.0 | 110.0 | 114.0 | 116.5 | 1.12 |
| LBXGH | 5.4 | 5.5 | 5.5 | 5.5 | 5.5 | 5.6 | 5.6 | 5.5 | 1.04 |
| LBXHGB | 14.3 | 14.2 | 14.1 | 13.9 | 14.0 | 13.9 | 14.0 | 13.9 | 1.03 |
| LBXTC | 195.0 | 193.0 | 192.0 | 191.0 | 186.0 | 187.0 | 182.0 | 185.0 | 1.07 |
| LBDHDD | 52.0 | 50.0 | 50.0 | 50.0 | 50.0 | 51.0 | 51.0 | 52.0 | 1.04 |
| BMXBMI | 27.66 | 27.99 | 28.13 | 27.6 | 27.9 | 28.5 | 28.8 | 28.5 | 1.04 |
| LBXPLTSI | 268.0 | 259.5 | 233.0 | 230.0 | 229.0 | 234.0 | 238.0 | 248.0 | 1.17 |
| LBXRDW | 12.6 | 12.6 | 12.6 | 12.8 | 13.5 | 13.5 | 13.6 | 13.6 | 1.08 |

No unit changes. Platelets and RDW drift between cycles and CDC gives no equation for them, so they should be treated with care as features.

## 5. Missing-value codes

1,810 "refused" or "don't know" answers are converted to missing on load. The codes are in `config.yaml`. A blank means the question was not in that cycle.

| Column | 2005-2006 | 2007-2008 | 2009-2010 | 2011-2012 | 2013-2014 | 2015-2016 | 2017-2020 | 2021-2023 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DMDEDUC2 | 9 | 7 | 15 | 5 | 7 | 5 | 15 | 11 |
| DIQ010 | 9 | 9 | 6 | 6 | 6 | 4 | 8 | 4 |
| DIQ050 | 0 | 0 | 1 | 1 | 3 | 3 | 1 | 0 |
| DIQ160 | 19 | 11 | 10 | 7 | 8 | 11 | 16 | 15 |
| DID040 | 8 | 7 | 3 | 7 | 8 | 12 | 16 | 24 |
| BPQ020 | 16 | 6 | 13 | 9 | 5 | 6 | 12 | 11 |
| BPQ030 | 8 | 8 | 12 | 5 | 8 | 14 | 15 | 26 |
| BPQ040A | 5 | 1 | 0 | 3 | 2 | 1 | 4 |  |
| BPQ050A | 1 | 1 | 0 | 1 | 1 | 0 | 0 |  |
| BPQ080 | 23 | 35 | 34 | 37 | 36 | 44 | 68 | 54 |
| BPQ090D | 3 | 5 | 1 | 8 | 7 | 18 | 23 |  |
| BPQ100D | 1 | 0 | 1 | 2 | 4 | 1 | 10 |  |
| MCQ160B | 17 | 25 | 19 | 15 | 8 | 11 | 23 | 17 |
| MCQ160C | 26 | 29 | 28 | 21 | 18 | 26 | 28 | 34 |
| MCQ160D | 17 | 22 | 18 | 18 | 8 | 18 | 41 | 25 |
| MCQ160E | 8 | 11 | 17 | 7 | 3 | 9 | 14 | 13 |
| MCQ160F | 9 | 18 | 8 | 4 | 5 | 5 | 16 | 21 |
| SMQ020 | 6 | 6 | 0 | 6 | 2 | 11 | 5 | 14 |
| SMQ040 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| ALQ101 | 5 | 6 | 3 | 3 | 8 | 3 |  |  |
| ALQ130 | 2 | 11 | 2 | 5 | 3 | 4 | 10 | 14 |
| DIQ070 |  |  | 2 | 3 | 2 | 2 | 5 | 7 |
| ALQ111 |  |  |  |  |  |  | 0 | 5 |
| ALQ121 |  |  |  |  |  |  | 4 | 5 |
| BPQ150 |  |  |  |  |  |  |  | 4 |
| BPQ101D |  |  |  |  |  |  |  | 33 |

`DID040` = 666 means "less than 1 year old" and is kept. Exact zeros are restored on load, because pandas reads them from these files as 5.4e-79.

## 6. Lab methods and calibration

Taken from the CDC documentation page of `BIOPRO` and `ALB_CR` in every cycle. The equations are in `src/calibration.py` and tested in `tests/test_calibration.py`. The common scale is the 2007-2016 assays.

| Cycle | Serum creatinine | Urine creatinine | Urine albumin | Source |
| --- | --- | --- | --- | --- |
| 2005-2006 | `-0.016 + 0.978 * x`, "highly recommended" | Piecewise, see below | None | [BIOPRO_D](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/BIOPRO_D.htm), [ALB_CR_E](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/ALB_CR_E.htm) |
| 2007-2008 | None, CDC already adjusted the 2007 values | None | None | [BIOPRO_E](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/BIOPRO_E.htm), [ALB_CR_E](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/ALB_CR_E.htm) |
| 2009-2010 | None, traceable to IDMS | None | None | [BIOPRO_F](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BIOPRO_F.htm), [ALB_CR_F](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/ALB_CR_F.htm) |
| 2011-2012 | None, traceable to IDMS | None | None | [BIOPRO_G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BIOPRO_G.htm), [ALB_CR_G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/ALB_CR_G.htm) |
| 2013-2014 | None, traceable to IDMS | None | None | [BIOPRO_H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/BIOPRO_H.htm), [ALB_CR_H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/ALB_CR_H.htm) |
| 2015-2016 | None, traceable to IDMS | None | None | [BIOPRO_I](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BIOPRO_I.htm), [ALB_CR_I](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/ALB_CR_I.htm) |
| 2017-2020 | `-0.06945 + 1.051 * x` | None | None | [P_BIOPRO](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BIOPRO.htm), [P_ALB_CR](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_ALB_CR.htm) |
| 2021-2023 | Same as 2017-2020 | None, "no adjustment" | `-1.643 + 1.189 * x` | [BIOPRO_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BIOPRO_L.htm), [ALB_CR_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/ALB_CR_L.htm) |

Urine creatinine, 2005-2006 (Jaffe to enzymatic method):

- below 75: `(1.02 * sqrt(x) - 0.36)^2`
- 75 to below 250: `(1.05 * sqrt(x) - 0.74)^2`
- 250 and above: `(1.01 * sqrt(x) - 0.10)^2`

On when to use the 2017 and 2021 equations, the documentation says they are recommended "when combining" the newer data "with previous cycles".

**One step is our own reasoning.** CDC gives no direct equation from 2021-2023 serum creatinine to the 2007-2016 scale. It says no adjustment is needed between 2017-2020 and 2021-2023, so we treat both as one scale and use the same equation.

**Features.** The same studies cover the other biochemistry analytes. Adult medians and the CDC-measured shifts:

| Column | Analyte | Median 2015-2016 | Median 2017-2020 | Median 2021-2023 | CDC shift, 2017 | CDC shift, 2021 |
| --- | --- | --- | --- | --- | --- | --- |
| LBXSAPSI | Alkaline phosphatase | 66.0 | 74.0 | 80.0 | +9.7% (equation) | +9.7% (equation) |
| LBXSATSI | ALT | 21.0 | 17.0 | 18.0 | -15.5% (equation) | +7.0% (equation) |
| LBXSASSI | AST | 23.0 | 19.0 | 20.0 | -18.0% (equation) | +0.6% |
| LBXSGTSI | GGT | 20.0 | 21.0 | 20.0 | +7.7% (equation) | +0.7% (equation) |
| LBXSLDSI | LDH | 126.0 | 154.0 | 161.0 | +14.9% (equation) | +0.5% (equation) |
| LBXSAL | Albumin | 4.3 | 4.1 | 4.1 | -4.4% (equation) | +1.5% |
| LBXSBU | BUN | 14.0 | 14.0 | 14.0 | -3.4% (equation) | -2.7% (equation) |
| LBXSUA | Uric acid | 5.3 | 5.3 | 5.1 | +2.4% (equation) | -0.0% |
| LBXSIR | Iron | 77.0 | 82.0 | 85.0 | +10.0% (equation) | +3.6% (equation) |
| LBXSGL | Glucose | 94.0 | 93.0 | 95.0 | +2.4% | +4.3% (equation) |
| LBXSC3SI | Bicarbonate | 25.0 | 25.0 | 25.0 | +1.7% | -7.7% (equation) |
| LBXSTB | Total bilirubin | 0.5 | 0.4 | 0.4 | -3.2% | -6.6% (equation) |
| LBXSNASI | Sodium | 139.0 | 141.0 | 140.0 | +0.8% | +0.6% (equation) |
| LBXSKSI | Potassium | 3.92 | 4.1 | 4.1 | -1.4% | +2.7% (equation) |
| LBXSCLSI | Chloride | 103.0 | 101.0 | 102.0 | -1.4% | -0.8% (equation) |

**Sodium is the exception and stays uncorrected.** Its 2021 equation comes from a weak correlation (r = 0.645). Applying it would cut the adult standard deviation in 2021-2023 from 2.48 to 1.73, against 2.2 to 2.6 in the other cycles, while the mean hardly moves (139.4 to 139.3).

**Bicarbonate is uncertain.** The 2021 equation moves its adult mean from 24.5 to 26.4, above every other cycle (24.5 to 25.5). It is applied as documented, and its effect should be checked in the ablations.

HbA1c, total cholesterol and HDL need no adjustment in 2021-2023. Blood pressure moved from a mercury device to an automatic one in 2017, so part of any change there comes from the device.

## 7. Plausibility of the label inputs

Adults 20+, not recorded as pregnant (781 excluded), with serum creatinine and both urine values. Age is capped at 80 in every cycle.

| Cycle | Adults | Median eGFR | Median UACR | eGFR < 60 | UACR >= 30 | CKD proxy, uncorrected | CKD proxy, corrected | Labels changed | CKD proxy, corrected and weighted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2005-2006 | 4091 | 95 | 7.2 | 8.8% | 13.3% | 19.2% | 18.7% | 63 | 13.7% |
| 2007-2008 | 5155 | 97 | 7.4 | 7.7% | 13.8% | 18.5% | 18.5% | 0 | 13.1% |
| 2009-2010 | 5557 | 97 | 6.6 | 7.7% | 10.8% | 15.9% | 15.9% | 0 | 11.9% |
| 2011-2012 | 4782 | 98 | 7.0 | 7.9% | 12.9% | 17.4% | 17.4% | 0 | 13.3% |
| 2013-2014 | 5186 | 97 | 7.3 | 7.8% | 12.0% | 17.1% | 17.1% | 0 | 14.6% |
| 2015-2016 | 5014 | 99 | 7.5 | 7.1% | 12.7% | 16.9% | 16.9% | 0 | 13.5% |
| 2017-2020 | 7667 | 99 | 7.6 | 7.7% | 13.9% | 18.7% | 18.4% | 24 | 13.8% |
| 2021-2023 | 5307 | 96 | 7.6 | 8.2% | 12.6% | 17.4% | 18.0% | 73 | 14.6% |
| All | 42759 | 97 | 7.3 | 7.8% | 12.8% | 17.7% | 17.6% | 160 |  |

The weighted rate is the one to compare with the low-to-mid teens expected for US adults. Unweighted rates are higher because the survey deliberately over-samples older people and some minority groups.

How to handle a missing UACR:

| Rule | Adults | CKD proxy |
| --- | --- | --- |
| Drop if UACR is missing | 42759 | 17.6% |
| Use eGFR alone if UACR is missing | 43445 | 17.8% |
| (the people with missing UACR) | 686 | 29.9% |

Osmolality check: `1.86*Na + glucose/18 + BUN/2.8 + 9` matches `LBXSOSSI` to within 1 unit for 97.3% of adults (r = 0.996).

## 8. Deviations and decisions

| Deviation | Decision | Status |
| --- | --- | --- |
| Serum creatinine method differs in 2005-2006 and from 2017 | Apply the CDC equations above | Done |
| Urine creatinine method differs in 2005-2006 | Apply the CDC piecewise equation | Done |
| Urine albumin method differs in 2021-2023 | Apply the CDC backward equation, with a floor at the old fill value (0.21) | Done |
| Biochemistry features shift in 2017 and 2021 | Apply the CDC equations to features too, except sodium | Done |
| Osmolality is calculated from BUN | Not carried into the merged table. Also to be covered by the leakage test | Done, test in Phase 6 |
| 686 adults have creatinine but no UACR | Drop them, because eGFR alone would miss albuminuria. They look higher risk, so this is a limitation | Agreed for Phase 4 |
| Age top-code is 85 in 2005-2006 and 80 later (348 adults over 80) | Cap age at 80 everywhere | Done |
| 1,581 diastolic readings of 0 | Set to missing before averaging | Done |
| Pregnancy could not be determined for 1082 adults | Keep them, and exclude only confirmed pregnancies | Proposed for Phase 4 |
| Renamed columns | Map to one name | Done |
| Triglycerides and LDL: fasting subsample, new method in 2021 | Leave out of the main feature sets | Proposed for Phase 6 |
| Platelets and RDW drift with no CDC equation | Keep, and check the effect in the ablations | Documented |
| Blood pressure device changed in 2017 | Keep both and report it as a limitation | Documented |
| Refused and don't know codes | Convert to missing | Fixed on load |
| Zeros read as 5.4e-79 | Restore to 0 | Fixed on load |
