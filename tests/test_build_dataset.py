import numpy as np
import pandas as pd
import pytest

from build_dataset import alcohol, blood_pressure, bp_cholesterol, diabetes, smoking
from calibration import correct_feature, correct_triglycerides

NA = np.nan


def frame(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame({"SEQN": range(n), **cols})


def check(series, want):
    np.testing.assert_allclose(series.to_numpy(float), want)


def test_blood_pressure_ignores_zero_diastolic():
    bp = blood_pressure(frame(BPXSY1=[120, NA], BPXSY2=[130, NA], BPXDI1=[0, NA], BPXDI2=[70, NA], BPXPLS=[60, NA]))
    check(bp.systolic_bp, [125, NA])
    check(bp.diastolic_bp, [70, NA])


def test_blood_pressure_reads_the_newer_device():
    bp = blood_pressure(frame(BPXOSY1=[110], BPXOSY2=[114], BPXODI1=[70], BPXODI2=[74], BPXOPLS1=[60], BPXOPLS2=[64]))
    assert bp.iloc[0].tolist()[1:] == [112, 72, 62]


def test_insulin_is_no_when_there_is_no_diabetes():
    d = diabetes(frame(DIQ010=[1, 1, 2, 3, NA], DIQ050=[1, 2, NA, NA, NA]))
    check(d.diabetes_dx, [1, 1, 0, 0, NA])
    check(d.insulin, [1, 0, 0, 0, NA])


def test_skipped_follow_ups_are_no_in_older_cycles():
    q = bp_cholesterol(frame(
        BPQ020=[1, 1, 2, NA], BPQ040A=[1, 2, NA, NA], BPQ050A=[1, NA, NA, NA],
        BPQ060=[1, 1, 2, 9], BPQ080=[1, 2, NA, NA], BPQ090D=[1, NA, NA, NA], BPQ100D=[1, NA, NA, NA]))
    check(q.bp_meds, [1, 0, 0, NA])
    check(q.high_cholesterol_dx, [1, 0, 0, NA])
    check(q.cholesterol_meds, [1, 0, 0, NA])


def test_newest_cycle_asks_cholesterol_medication_directly():
    q = bp_cholesterol(frame(BPQ020=[2, 1], BPQ150=[NA, 1], BPQ080=[2, 2], BPQ101D=[1, NA]))
    check(q.bp_meds, [0, 1])
    check(q.cholesterol_meds, [1, NA])


def test_smoking_levels():
    check(smoking(frame(SMQ020=[2, 1, 1, 1, NA], SMQ040=[NA, 3, 1, 2, NA])).smoking, [0, 1, 2, 2, NA])


def test_alcohol_is_zero_for_non_drinkers():
    check(alcohol(frame(ALQ110=[2, NA, NA, NA], ALQ120Q=[NA, 0, 3, NA], ALQ130=[NA, NA, 2, NA])).drinks_per_day, [0, 0, 2, NA])
    check(alcohol(frame(ALQ111=[2, 1, 1], ALQ121=[NA, 0, 5], ALQ130=[NA, NA, 3])).drinks_per_day, [0, 0, 3])


# CDC forward equations, used to check that ours undo them.
@pytest.mark.parametrize("col,slope,intercept,x", [
    ("LBXSAL", 0.9581, -0.0108, 4.3), ("LBXSASSI", 0.9822, -3.695, 23), ("LBXSATSI", 0.9869, -2.653, 21),
    ("LBXSBU", 0.9992, -0.4484, 14), ("LBXSGTSI", 1.243, -2.938, 20), ("LBXSIR", 1.023, 4.597, 80),
    ("LBXSLDSI", 1.167, -2.407, 126), ("LBXSUA", 1.073, -0.2495, 5.3)])
def test_2017_features_return_to_the_old_scale(col, slope, intercept, x):
    assert correct_feature(intercept + slope * x, col, "2017-2020") == pytest.approx(x, rel=0.01)


def test_alkaline_phosphatase_uses_the_log_equation():
    cobas = 10 ** (0.9986 * np.log10(66) + 0.04288)
    assert correct_feature(cobas, "LBXSAPSI", "2017-2020") == pytest.approx(66, rel=0.01)


@pytest.mark.parametrize("col,slope,intercept,x", [
    ("LBXSGL", 1.034, 0.8089, 95), ("LBXSKSI", 1.083, -0.2283, 4.1), ("LBXSC3SI", 0.9788, -1.341, 25),
    ("LBXSCLSI", 1.088, -9.942, 102), ("LBXSTB", 0.9881, -0.01772, 0.5)])
def test_2021_features_return_to_the_2017_scale(col, slope, intercept, x):
    assert correct_feature(intercept + slope * x, col, "2021-2023") == pytest.approx(x, rel=0.01)


def test_2021_alt_takes_both_steps():
    cobas6000 = 0.9869 * 21 - 2.653
    assert correct_feature(1.477 + 0.9663 * cobas6000, "LBXSATSI", "2021-2023") == pytest.approx(21, rel=0.01)


def test_untouched_columns_and_cycles():
    assert correct_feature(139.0, "LBXSNASI", "2021-2023") == 139.0
    assert correct_feature(23.0, "LBXSASSI", "2013-2014") == 23.0
    assert correct_triglycerides(100.0, "2017-2020") == 100.0
    assert correct_triglycerides(114.65, "2021-2023") == pytest.approx(100, abs=0.1)
