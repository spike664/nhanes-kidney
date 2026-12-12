"""Lab method corrections for the three measurements behind the label.

NHANES changed instruments and methods over the years. These equations come from
the CDC documentation and put every cycle on the scale of the 2007-2016 assays.

Serum creatinine
  2005-2006: "highly recommended" correction to standard creatinine (BIOPRO_D).
  2007-2016: none. The 2007 values were already adjusted by CDC before release.
  2017-2020: backward equation, Cobas 6000 to DxC 660i (P_BIOPRO).
  2021-2023: no adjustment is recommended relative to 2017-2020 (BIOPRO_L), so these
             values share the 2017-2020 scale and take the same equation.
Urine creatinine
  2005-2006: piecewise equation, Jaffe to enzymatic method (ALB_CR_E).
Urine albumin
  2021-2023: backward equation, LC-MS/MS to fluorescent immunoassay (ALB_CR_L).
"""
import numpy as np

# cycle: (slope, intercept)
SERUM_CREATININE = {
    "2005-2006": (0.978, -0.016),
    "2017-2020": (1.051, -0.06945),
    "2021-2023": (1.051, -0.06945),
}
URINE_ALBUMIN = {"2021-2023": (1.189, -1.643)}

# 0.30 ug/mL detection limit of the immunoassay over sqrt(2), the fill value CDC uses.
ALBUMIN_FLOOR = 0.30 / np.sqrt(2)


def correct_serum_creatinine(x, cycle: str):
    slope, intercept = SERUM_CREATININE.get(cycle, (1.0, 0.0))
    return intercept + slope * np.asarray(x, float)


def correct_urine_creatinine(x, cycle: str):
    x = np.asarray(x, float)
    if cycle != "2005-2006":
        return x
    root = np.sqrt(x)
    return np.select(
        [x < 75, x < 250, x >= 250],
        [(1.02 * root - 0.36) ** 2, (1.05 * root - 0.74) ** 2, (1.01 * root - 0.10) ** 2],
        default=np.nan,
    )


def correct_urine_albumin(x, cycle: str):
    """The 2021-2023 equation goes negative below 1.4 ug/mL, so results stop at the floor."""
    x = np.asarray(x, float)
    if cycle not in URINE_ALBUMIN:
        return x
    slope, intercept = URINE_ALBUMIN[cycle]
    return np.maximum(intercept + slope * x, ALBUMIN_FLOOR)
