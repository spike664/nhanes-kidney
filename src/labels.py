"""Kidney function formulas behind the CKD proxy label."""
import numpy as np


def egfr_ckdepi_2021(scr, age, female):
    """CKD-EPI 2021 (race-free) eGFR in mL/min/1.73m2. scr is serum creatinine in mg/dL."""
    scr, age, female = np.asarray(scr, float), np.asarray(age, float), np.asarray(female, bool)
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = scr / kappa
    return (142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.200
            * 0.9938 ** age * np.where(female, 1.012, 1.0))


def uacr_mg_g(urine_albumin_ug_ml, urine_creatinine_mg_dl):
    """Urine albumin-to-creatinine ratio in mg/g."""
    return np.asarray(urine_albumin_ug_ml, float) / np.asarray(urine_creatinine_mg_dl, float) * 100
