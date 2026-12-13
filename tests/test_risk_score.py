import numpy as np
import pandas as pd
import pytest

from labels import LABEL_COLUMNS
from risk_score import ALWAYS_ASKED, COMMON_LABS, MORE_LABS, blank_out, build_row, fill_blanks, typical_values
from utils import ROOT, load_config

CFG = load_config()
APP_MODEL = ROOT / "models" / "app_model.joblib"
needs_model = pytest.mark.skipif(not APP_MODEL.exists(), reason="run python src/risk_score.py first")
PERSON = {c: 0.0 for c in ALWAYS_ASKED} | {"RIDAGEYR": 50.0, "RIAGENDR": 2, "BMXHT": 170.0, "BMXWT": 80.0, "BMXWAIST": 90.0,
                                         "systolic_bp": 120.0, "diastolic_bp": 80.0}


def test_app_never_asks_for_a_kidney_test():
    assert not set(ALWAYS_ASKED + COMMON_LABS + MORE_LABS) & (set(LABEL_COLUMNS) | {"LBXSBU", "LBXSOSSI"})


def test_build_row_derives_features():
    x = build_row(PERSON | {"LBXSTP": 7.0, "LBXSAL": 4.0, "LBXGH": None}, CFG["implausible"]).iloc[0]
    assert x.BMXBMI == pytest.approx(80 / 1.7**2)
    assert x.LBXSGB == 3 and x.pulse_pressure == 40 and x.female == 1
    assert np.isnan(x.LBXGH) and np.isnan(x.non_hdl_cholesterol)


def test_blanks_take_the_typical_value_of_the_same_age_and_sex():
    train = pd.DataFrame({"RIDAGEYR": [25, 30, 75, 75], "female": [1.0, 1, 1, 0], "v": [1.0, 3, 10, 20]})
    x = pd.DataFrame({"RIDAGEYR": [35, 71, 80, 22], "female": [1.0, 1, 0, 1], "v": [np.nan, np.nan, np.nan, 9]})
    assert fill_blanks(x, typical_values(train)).v.tolist() == [2, 10, 20, 9]


@needs_model
def test_app_and_single_person_paths_agree():
    import joblib
    from features import make_features
    model = joblib.load(APP_MODEL)
    rows = model.reference.head(50)
    asked = ALWAYS_ASKED + COMMON_LABS + MORE_LABS
    bulk = model.raw_score(make_features(blank_out(rows, asked), "A", model.limits))
    for i in range(0, 50, 7):
        answers = {k: (None if np.isnan(v) else v) for k, v in rows.iloc[i].items()}
        assert model.raw_score(build_row(answers, model.limits))[0] == pytest.approx(bulk[i])


@needs_model
def test_app_runs_and_shows_the_warning():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()
    assert not app.exception and "Not medical advice" in app.error[0].value
    app.number_input(key="age").set_value(74)
    app.checkbox(key="diabetes_dx").check()
    app.number_input(key="LBXGH").set_value(8.5)
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value.endswith("%") and int(app.metric[0].value[:-1]) > 20
    app.number_input(key="diastolic").set_value(150)
    app.button[0].click().run()
    assert not app.metric and "smaller" in app.error[1].value
