import numpy as np
import pandas as pd

from features import FLAGS, NUMERIC, drop_implausible, make_features

LIMITS = {"diastolic_bp": [20, None], "drinks_per_day": [None, 24]}


def cohort(**changes):
    n = len(next(iter(changes.values())))
    base = {c: [1.0] * n for c in NUMERIC + FLAGS}
    base |= {"LBXTC": [200.0] * n, "LBDHDD": [50.0] * n, "BMXWAIST": [90.0] * n, "BMXHT": [180.0] * n,
             "systolic_bp": [120.0] * n, "diastolic_bp": [80.0] * n, "LBXGH": [5.0] * n, "diabetes_dx": [0.0] * n,
             "smoking": [0.0] * n, "RIAGENDR": [1] * n, "RIDRETH1": [3] * n}
    return pd.DataFrame(base | changes)


def make(**changes):
    return make_features(cohort(**changes), "A", LIMITS)


def check(series, want):
    np.testing.assert_allclose(series.to_numpy(float), want)


def test_derived_values():
    x = make(RIAGENDR=[2])
    assert x.loc[0, ["pulse_pressure", "non_hdl_cholesterol", "waist_to_height", "female"]].tolist() == [40, 150, 0.5, 1]


def test_diabetes_from_either_source():
    nan = np.nan
    x = make(diabetes_dx=[0, 1, 0, nan, nan, 1], LBXGH=[6.4, 5.0, 6.5, 7.0, nan, nan])
    check(x.diabetes, [0, 1, 1, 1, nan, 1])


def test_smoking_flags_keep_missing():
    x = make(smoking=[0, 1, 2, np.nan])
    check(x.former_smoker, [0, 1, 0, np.nan])
    check(x.current_smoker, [0, 0, 1, np.nan])


def test_race_is_one_hot():
    x = make(RIDRETH1=[1, 4])
    assert (x.filter(like="race_").sum(axis=1) == 1).all()
    assert x.race_black.tolist() == [0, 1]


def test_implausible_values_become_missing_without_touching_the_input():
    df = cohort(diastolic_bp=[19.0, 20.0, 80.0], drinks_per_day=[24.0, 25.0, np.nan])
    out = drop_implausible(df, LIMITS)
    check(out.diastolic_bp, [np.nan, 20, 80])
    check(out.drinks_per_day, [24, np.nan, np.nan])
    assert df.diastolic_bp[0] == 19
    assert np.isnan(make_features(df, "A", LIMITS).pulse_pressure[0])
