import numpy as np
import pandas as pd
import pytest

from labels import add_labels, egfr_ckdepi_2021, select_cohort, uacr_mg_g


def test_egfr_at_kappa_reduces_to_age_and_sex_terms():
    assert egfr_ckdepi_2021(0.9, 40, False) == pytest.approx(142 * 0.9938**40)
    assert egfr_ckdepi_2021(0.7, 40, True) == pytest.approx(142 * 0.9938**40 * 1.012)


def test_healthy_40_year_old_man_is_normal():
    assert 100 < egfr_ckdepi_2021(0.9, 40, False) < 120


def test_egfr_falls_with_creatinine_and_age():
    assert np.all(np.diff(egfr_ckdepi_2021([0.5, 0.8, 1.2, 3.0], 60, True)) < 0)
    assert np.all(np.diff(egfr_ckdepi_2021(1.0, [30, 50, 70], False)) < 0)


def test_uacr_units():
    # 30 ug/mL is 30 mg/L and 100 mg/dL is 1 g/L, so the ratio is 30 mg/g.
    assert uacr_mg_g(30, 100) == pytest.approx(30)


def test_missing_inputs_stay_missing():
    assert np.isnan(egfr_ckdepi_2021(np.nan, 40, False))
    assert np.isnan(uacr_mg_g(10, np.nan))


def person(**changes):
    base = dict(RIDAGEYR=50, RIAGENDR=1, RIDSTATR=2, RIDEXPRG=np.nan, LBXSCR=0.9, URXUMA=5.0, URXUCR=100.0)
    return {**base, **changes}


def test_label_is_either_condition():
    df = pd.DataFrame([person(), person(LBXSCR=2.0), person(URXUMA=50), person(LBXSCR=2.0, URXUMA=50)])
    out = add_labels(df, 60, 30)
    assert out.low_egfr.tolist() == [0, 1, 0, 1]
    assert out.albuminuria.tolist() == [0, 0, 1, 1]
    assert out.ckd_proxy.tolist() == [0, 1, 1, 1]


def test_thresholds_follow_the_definition():
    # UACR of exactly 30 counts. eGFR of exactly the threshold does not.
    df = pd.DataFrame([person(URXUMA=30), person()])
    egfr = add_labels(df, 60, 30).egfr.iloc[1]
    assert add_labels(df, 60, 30).ckd_proxy.tolist() == [1, 0]
    assert add_labels(df, egfr, 30).low_egfr.iloc[1] == 0


def test_stages():
    out = add_labels(pd.DataFrame([person(), person(LBXSCR=8.0, URXUMA=301), person(URXUMA=300)]), 60, 30)
    assert out.egfr_stage.tolist() == ["G1", "G5", "G1"]
    assert out.albuminuria_stage.tolist() == ["A1", "A3", "A2"]


def test_missing_inputs_are_refused():
    with pytest.raises(ValueError):
        add_labels(pd.DataFrame([person(URXUMA=np.nan)]), 60, 30)


def test_cohort_rules():
    df = pd.DataFrame([person(), person(RIDAGEYR=19), person(RIDSTATR=1), person(RIDEXPRG=1), person(RIDEXPRG=3),
                       person(LBXSCR=np.nan), person(URXUMA=np.nan), person(URXUCR=np.nan)])
    cohort, flow = select_cohort(df, 20)
    assert len(cohort) == 2
    assert flow["Dropped"].tolist() == [0, 1, 1, 1, 1, 2]
