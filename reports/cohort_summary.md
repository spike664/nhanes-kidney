# Cohort and label summary

Written by `python src/labels.py`. CKD proxy = eGFR < 60 (CKD-EPI 2021) or UACR >= 30 mg/g at a single visit. It is not a clinical diagnosis, which needs the finding to persist for at least three months.

## Cohort flow

| Step | Dropped | Remaining |
| --- | --- | --- |
| All participants | 0 | 88429 |
| Under 20 years old | 37208 | 51221 |
| Interview only, no exam | 3693 | 47528 |
| Pregnant | 770 | 46758 |
| No serum creatinine | 3313 | 43445 |
| No UACR (urine albumin or creatinine missing) | 686 | 42759 |

People without UACR are dropped, not labelled from eGFR alone, because that would miss albuminuria. They have low eGFR more often than the rest, so the cohort may slightly under-represent sicker people.

## CKD proxy by cycle

| Cycle | Adults | CKD proxy | Rate | Low eGFR only | Albuminuria only | Both | Weighted rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2005-2006 | 4091 | 766 | 18.7% | 5.4% | 9.9% | 3.4% | 13.7% |
| 2007-2008 | 5155 | 952 | 18.5% | 4.7% | 10.7% | 3.1% | 13.1% |
| 2009-2010 | 5557 | 883 | 15.9% | 5.1% | 8.2% | 2.6% | 11.9% |
| 2011-2012 | 4782 | 834 | 17.4% | 4.6% | 9.5% | 3.4% | 13.3% |
| 2013-2014 | 5186 | 885 | 17.1% | 5.1% | 9.3% | 2.7% | 14.6% |
| 2015-2016 | 5014 | 847 | 16.9% | 4.2% | 9.8% | 2.9% | 13.5% |
| 2017-2020 | 7667 | 1412 | 18.4% | 4.5% | 10.8% | 3.1% | 13.8% |
| 2021-2023 | 5307 | 954 | 18.0% | 5.4% | 9.8% | 2.8% | 14.6% |
| All | 42759 | 7533 | 17.6% | 4.8% | 9.8% | 3.0% |  |

The weighted rate uses the NHANES exam weights and estimates the US adult population for that cycle.

## CKD proxy by age

| Age | Adults | CKD proxy | eGFR < 60 | UACR >= 30 |
| --- | --- | --- | --- | --- |
| 20-24 | 3277 | 5.8% | 0.1% | 5.7% |
| 25-29 | 3225 | 5.1% | 0.3% | 5.0% |
| 30-34 | 3514 | 5.9% | 0.3% | 5.7% |
| 35-39 | 3481 | 8.8% | 0.7% | 8.4% |
| 40-44 | 3691 | 9.1% | 1.0% | 8.6% |
| 45-49 | 3531 | 10.2% | 1.6% | 9.3% |
| 50-54 | 3645 | 13.5% | 3.0% | 11.8% |
| 55-59 | 3346 | 15.3% | 4.4% | 12.6% |
| 60-64 | 4359 | 20.1% | 7.8% | 15.4% |
| 65-69 | 3328 | 26.2% | 13.5% | 17.8% |
| 70-74 | 2844 | 31.4% | 18.7% | 19.3% |
| 75-79 | 1910 | 44.8% | 30.7% | 25.1% |
| 80+ | 2608 | 56.4% | 40.1% | 31.8% |

![CKD proxy by age](figures/ckd_proxy_by_age.png)

Ages above 80 are recorded as 80, so eGFR is slightly overestimated in the oldest group.

## Stages (number of adults)

| eGFR stage | A1 | A2 | A3 |
| --- | --- | --- | --- |
| G1 | 24206 | 2154 | 284 |
| G2 | 11020 | 1498 | 250 |
| G3a | 1540 | 481 | 137 |
| G3b | 444 | 279 | 105 |
| G4 | 80 | 84 | 98 |
| G5 | 6 | 22 | 71 |

G1 to G5 go from normal to kidney failure. A1 is UACR below 30, A2 is 30 to 300, A3 is above 300.
