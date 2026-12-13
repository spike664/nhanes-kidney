"""Score one person with the main model. Used by the demo app.

This module and the files in app/model/ are all the app needs. The files hold the model, typical values
and group averages, with no survey records. `python src/risk_score.py` writes them.

Two things differ from the main evaluation:
- Blank inputs are filled with the typical value for the person's age group and sex. The model saw few
  blank lab results in training, so it has no reliable way of handling them itself. Filling blanks makes
  risks too low, so the score is recalibrated for the blood tests that were filled in.
- Race/ethnicity is not asked for. The prediction is averaged over the groups in the training data.
"""
import json
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FLAGS, NUMERIC, RACE, make_features

AGE_EDGES = [20, 40, 60, 70, 81]
AGE_LABELS = ["20-39", "40-59", "60-69", "70+"]
RACE_COLUMNS = list(RACE.values())

# What the app asks for, as cohort columns. Everything else is filled with typical values.
ALWAYS_ASKED = ["RIDAGEYR", "RIAGENDR", "BMXHT", "BMXWT", "BMXWAIST", "systolic_bp", "diastolic_bp", "smoking",
                "diabetes_dx", "insulin", "hypertension_dx", "bp_meds", "high_cholesterol_dx", "cholesterol_meds",
                "heart_failure", "coronary_disease", "angina", "heart_attack", "stroke"]
COMMON_LABS = ["LBXGH", "LBXSGL", "LBXTC", "LBDHDD", "LBXHGB", "LBXSUA", "LBXSAL", "LBXSATSI", "LBXSASSI"]
MORE_LABS = ["LBXSTP", "LBXSAPSI", "LBXSGTSI", "LBXSLDSI", "LBXSTB", "LBXSCA", "LBXSPH", "LBXSNASI", "LBXSKSI",
             "LBXSCLSI", "LBXSC3SI", "LBXSIR", "LBXWBCSI", "LBXLYPCT", "LBXRBCSI", "LBXMCVSI", "LBXMC", "LBXRDW", "LBXPLTSI"]


LABS = COMMON_LABS + MORE_LABS
# Some features need two results, and the common tests overlap in what they say.
LAB_PAIRS = [("LBXSTP", "LBXSAL"), *combinations(COMMON_LABS, 2)]
COHORT_COLUMNS = sorted({*NUMERIC, *FLAGS, *ALWAYS_ASKED, *LABS, "RIDRETH1"})


def age_group(age: pd.Series) -> pd.Series:
    return pd.cut(age, AGE_EDGES, right=False, labels=AGE_LABELS).astype(str)


def typical_values(x: pd.DataFrame) -> pd.DataFrame:
    return x.groupby([age_group(x["RIDAGEYR"]), x["female"].astype(int)]).median()


def fill_blanks(x: pd.DataFrame, typical: pd.DataFrame) -> pd.DataFrame:
    keys = pd.MultiIndex.from_arrays([age_group(x["RIDAGEYR"]), x["female"].astype(int)])
    filler = typical.reindex(keys).set_axis(x.index)
    return x.fillna(filler)


def build_row(answers: dict, limits: dict) -> pd.DataFrame:
    """Model features for one person, from cohort-style answers. Unanswered items stay missing."""
    row = {c: np.nan for c in COHORT_COLUMNS} | {k: v for k, v in answers.items() if v is not None}
    if not (np.isnan(row["BMXWT"]) or np.isnan(row["BMXHT"])):
        row["BMXBMI"] = row["BMXWT"] / (row["BMXHT"] / 100) ** 2
    if not (np.isnan(row["LBXSTP"]) or np.isnan(row["LBXSAL"])):
        row["LBXSGB"] = row["LBXSTP"] - row["LBXSAL"]
    return make_features(pd.DataFrame([row]), "A", limits)


def lab_design(answered) -> np.ndarray:
    """1, then 0/1 for each blood test and each pair of tests that was filled in."""
    have = set(answered)
    return np.array([1.0, *(lab in have for lab in LABS), *(a in have and b in have for a, b in LAB_PAIRS)], float)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class RiskModel:
    def __init__(self, booster: lgb.Booster, settings: dict):
        self.booster, self.settings = booster, settings
        self.columns, self.race_mix = booster.feature_name(), settings["race_mix"]
        self.limits, self.cut_off = settings["limits"], settings["cut_off"]
        self.calibration = np.array(settings["calibration"])  # one row per design column: intercept, slope
        index = pd.MultiIndex.from_tuples([tuple(g) for g in settings["groups"]])
        self.typical = pd.DataFrame(settings["typical"], index=index)
        self.group_rates = pd.Series(settings["group_rates"], index=index)

    @classmethod
    def load(cls, folder: Path) -> "RiskModel":
        # Read the text here: the library's own file reader can fail on non-English paths in Windows.
        booster = lgb.Booster(model_str=(folder / "model.txt").read_text(encoding="utf-8"))
        return cls(booster, json.loads((folder / "settings.json").read_text(encoding="utf-8")))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.txt").write_text(self.booster.model_to_string(), encoding="utf-8", newline="\n")
        (folder / "settings.json").write_text(json.dumps(self.settings, indent=1) + "\n", encoding="utf-8", newline="\n")

    def _average_over_race(self, x: pd.DataFrame, predict) -> np.ndarray:
        total = 0.0
        for group, weight in self.race_mix.items():
            x = x.assign(**{c: float(c == group) for c in RACE_COLUMNS})
            total = total + weight * predict(x[self.columns])
        return total

    def raw_score(self, x: pd.DataFrame) -> np.ndarray:
        return self._average_over_race(fill_blanks(x, self.typical), self.booster.predict)

    def calibrate(self, score, answered) -> np.ndarray:
        intercept, slope = lab_design(answered) @ self.calibration
        return 1 / (1 + np.exp(-(intercept + slope * logit(score))))

    def risk(self, answers: dict) -> float:
        """Risk for one person, from cohort-style answers. None means not filled in."""
        answered = [k for k, v in answers.items() if v is not None]
        return float(self.calibrate(self.raw_score(build_row(answers, self.limits)), answered)[0])

    def contributions(self, x: pd.DataFrame) -> pd.Series:
        """SHAP values for one person in log-odds, without the race columns and the baseline."""
        values = self._average_over_race(fill_blanks(x, self.typical),
                                         lambda d: self.booster.predict(d, pred_contrib=True)[0, :-1])
        return pd.Series(values, index=self.columns).drop(RACE_COLUMNS)

    def usual_rate(self, age: float, female: bool) -> tuple[str, float]:
        group = age_group(pd.Series([age]))[0]
        return group, float(self.group_rates[group, int(female)])
