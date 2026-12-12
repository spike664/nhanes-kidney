import numpy as np
import pytest

from calibration import (ALBUMIN_FLOOR, correct_serum_creatinine, correct_urine_albumin,
                         correct_urine_creatinine)

UNCORRECTED = ["2007-2008", "2009-2010", "2011-2012", "2013-2014", "2015-2016"]


def test_serum_creatinine_2005_reproduces_cdc_study_means():
    # BIOPRO_D reports means of 1.049 (NHANES) and 1.010 (standard) mg/dL.
    assert correct_serum_creatinine(1.049, "2005-2006") == pytest.approx(1.010, abs=0.001)


@pytest.mark.parametrize("cycle", ["2017-2020", "2021-2023"])
def test_serum_creatinine_backward_undoes_cdc_forward_equation(cycle):
    x = np.array([0.5, 0.85, 1.3, 3.0])
    cobas = 0.9515 * x + 0.06608
    assert correct_serum_creatinine(cobas, cycle) == pytest.approx(x, abs=0.005)


def test_urine_creatinine_2005_reproduces_cdc_crossover_mean():
    # ALB_CR_E reports crossover means of 140.6 (old) and 134.9 (new) mg/dL.
    assert correct_urine_creatinine(140.6, "2005-2006") == pytest.approx(134.9, rel=0.02)


def test_urine_creatinine_pieces():
    got = correct_urine_creatinine([49, 100, 400, np.nan], "2005-2006")
    want = [(1.02 * 7 - 0.36) ** 2, (1.05 * 10 - 0.74) ** 2, (1.01 * 20 - 0.10) ** 2, np.nan]
    assert got == pytest.approx(want, nan_ok=True)


def test_urine_albumin_2021():
    assert correct_urine_albumin(100, "2021-2023") == pytest.approx(117.257)
    assert correct_urine_albumin(0.5, "2021-2023") == pytest.approx(ALBUMIN_FLOOR)
    assert np.isnan(correct_urine_albumin(np.nan, "2021-2023"))


@pytest.mark.parametrize("cycle", UNCORRECTED)
def test_reference_cycles_are_unchanged(cycle):
    x = np.array([0.6, 1.0, 80.0, 300.0])
    for f in (correct_serum_creatinine, correct_urine_creatinine, correct_urine_albumin):
        assert f(x, cycle) == pytest.approx(x)
