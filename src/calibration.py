"""Lab method corrections for the label inputs and the biochemistry features.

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


# Other analytes. Backward equations from the CDC bridging studies, as (slope, intercept).
# 2021-2023 values go Cobas 8000 -> Cobas 6000 -> DxC 660i; 2017-2020 values take the last step only.
COBAS8000_TO_COBAS6000 = {  # BIOPRO_L
    "LBXSAPSI": (0.9041, 0.6098),
    "LBXSATSI": (1.035, -1.529),
    "LBXSBU": (1.021, 0.09386),
    "LBXSC3SI": (1.022, 1.37),
    "LBXSCLSI": (0.919, 9.137),
    "LBXSGL": (0.9669, -0.7821),
    "LBXSGTSI": (0.9444, 0.9735),
    "LBXSIR": (0.9918, -1.679),
    "LBXSKSI": (0.923, 0.2108),
    "LBXSLDSI": (0.979, 2.46),
    "LBXSTB": (1.012, 0.01793),
    # Sodium (0.6983, 41.95) is left out on purpose. Its bridging correlation was only 0.645, and
    # the equation shrinks the standard deviation by 30% while the mean hardly moves.
}
COBAS6000_TO_DXC = {  # P_BIOPRO
    "LBXSAL": (1.044, 0.01128),
    "LBXSAPSI": (1.001, -0.04294),  # on the log10 scale
    "LBXSASSI": (1.018, 3.762),
    "LBXSATSI": (1.013, 2.688),
    "LBXSBU": (1.001, 0.4488),
    "LBXSGTSI": (0.8042, 2.363),
    "LBXSIR": (0.9776, -4.494),
    "LBXSLDSI": (0.8568, 2.062),
    "LBXSUA": (0.9323, 0.2326),
}
LOG10_ANALYTES = {"LBXSAPSI"}
TRIGLYCERIDES_2021 = (0.9785, -12.19)  # TRIGLY_L, new method to glycerol-blanked method


def correct_feature(x, column: str, cycle: str):
    """Put a biochemistry feature on the 2007-2016 scale. Other columns and cycles pass through."""
    x = np.asarray(x, float)
    if cycle == "2021-2023" and column in COBAS8000_TO_COBAS6000:
        slope, intercept = COBAS8000_TO_COBAS6000[column]
        x = intercept + slope * x
    if cycle in ("2017-2020", "2021-2023") and column in COBAS6000_TO_DXC:
        slope, intercept = COBAS6000_TO_DXC[column]
        x = 10 ** (intercept + slope * np.log10(x)) if column in LOG10_ANALYTES else intercept + slope * x
    return x


def correct_triglycerides(x, cycle: str):
    x = np.asarray(x, float)
    if cycle != "2021-2023":
        return x
    slope, intercept = TRIGLYCERIDES_2021
    return intercept + slope * x
