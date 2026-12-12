import numpy as np
import pytest

from labels import egfr_ckdepi_2021, uacr_mg_g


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
