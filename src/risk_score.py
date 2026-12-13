"""Score one person with the main model. Used by the demo app.

Usage (from the project folder):
    python src/risk_score.py

Builds models/app_model.joblib and writes reports/app_check.md, which measures what the app's
simplifications cost. Both use the training and validation cycles only.

Two things differ from the main evaluation:
- Blank inputs are filled with the typical value for the person's age group and sex. The model saw few
  blank lab results in training, so it has no reliable way of handling them itself. Filling blanks
  pulls scores towards the average and makes risks too low, so the score is recalibrated for the
  exact set of fields that were filled in, on validation data with the same fields blanked out.
- Race/ethnicity is not asked for. The prediction is averaged over the groups in the training data.
"""
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from evaluate import Calibrator, calibration_stats, choose_calibrator, cut_for_specificity
from features import RACE, make_features
from metrics import score_all
from split import load_split
from utils import ROOT, load_config, markdown_table, pct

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


def age_group(age: pd.Series) -> pd.Series:
    return pd.cut(age, AGE_EDGES, right=False, labels=AGE_LABELS).astype(str)


def typical_values(x: pd.DataFrame) -> pd.DataFrame:
    return x.groupby([age_group(x["RIDAGEYR"]), x["female"].astype(int)]).median()


def fill_blanks(x: pd.DataFrame, typical: pd.DataFrame) -> pd.DataFrame:
    keys = pd.MultiIndex.from_arrays([age_group(x["RIDAGEYR"]), x["female"].astype(int)])
    filler = typical.reindex(keys)[x.columns].set_axis(x.index)
    return x.fillna(filler)


def build_row(answers: dict, limits: dict) -> pd.DataFrame:
    """Model features for one person, from cohort-style answers. Unanswered items stay missing."""
    row = {c: np.nan for c in _cohort_columns()} | {k: v for k, v in answers.items() if v is not None}
    if not (np.isnan(row["BMXWT"]) or np.isnan(row["BMXHT"])):
        row["BMXBMI"] = row["BMXWT"] / (row["BMXHT"] / 100) ** 2
    if not (np.isnan(row["LBXSTP"]) or np.isnan(row["LBXSAL"])):
        row["LBXSGB"] = row["LBXSTP"] - row["LBXSAL"]
    return make_features(pd.DataFrame([row]), "A", limits)


def _cohort_columns() -> list[str]:
    from features import FLAGS, NUMERIC
    return sorted({*NUMERIC, *FLAGS, *ALWAYS_ASKED, *COMMON_LABS, *MORE_LABS, "RIDRETH1"})


class RiskModel:
    def __init__(self, model, columns, typical, race_mix, limits, cut_off, group_rates, reference, reference_y):
        self.model, self.columns, self.typical, self.race_mix = model, columns, typical, race_mix
        self.limits, self.cut_off, self.group_rates = limits, cut_off, group_rates
        self.reference, self.reference_y = reference, reference_y  # validation rows, used to recalibrate
        self._calibrators = {}

    def _average_over_race(self, x: pd.DataFrame, predict) -> np.ndarray:
        total = 0.0
        for group, weight in self.race_mix.items():
            x = x.assign(**{c: float(c == group) for c in RACE_COLUMNS})
            total = total + weight * predict(x[self.columns])
        return total

    def raw_score(self, x: pd.DataFrame) -> np.ndarray:
        return self._average_over_race(fill_blanks(x, self.typical), lambda d: self.model.predict_proba(d)[:, 1])

    def calibrator(self, answered) -> Calibrator:
        """Calibration for people who filled in exactly these cohort columns."""
        key = frozenset(answered)
        if key not in self._calibrators:
            x = make_features(blank_out(self.reference, sorted(key)), "A", self.limits)
            self._calibrators[key] = Calibrator("platt").fit(self.raw_score(x), self.reference_y)
        return self._calibrators[key]

    def risk(self, answers: dict) -> float:
        """Risk for one person, from cohort-style answers. None means not filled in."""
        answered = [k for k, v in answers.items() if v is not None]
        return float(self.calibrator(answered)(self.raw_score(build_row(answers, self.limits)))[0])

    def contributions(self, x: pd.DataFrame) -> pd.Series:
        """SHAP values for one person in log-odds, without the race columns and the baseline."""
        values = self._average_over_race(fill_blanks(x, self.typical),
                                         lambda d: self.model.booster_.predict(d, pred_contrib=True)[0, :-1])
        return pd.Series(values, index=self.columns).drop(RACE_COLUMNS)

    def usual_rate(self, age: float, female: bool) -> tuple[str, float]:
        group = age_group(pd.Series([age]))[0]
        return group, float(self.group_rates[group, int(female)])


def blank_out(rows: pd.DataFrame, keep: list[str]) -> pd.DataFrame:
    """The cohort as the app would see it if only `keep` had been filled in."""
    asked = rows[list(keep)].copy()
    if {"BMXWT", "BMXHT"} <= set(keep):
        asked["BMXBMI"] = rows["BMXWT"] / (rows["BMXHT"] / 100) ** 2
    if {"LBXSTP", "LBXSAL"} <= set(keep):
        asked["LBXSGB"] = rows["LBXSTP"] - rows["LBXSAL"]
    return asked.reindex(columns=_cohort_columns())


def cross_calibrated(score: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Recalibrated risks where nobody is scored by a calibration they helped to fit."""
    out = np.zeros(len(y))
    for fit, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(score, y):
        out[held] = Calibrator("platt").fit(score[fit], y[fit])(score[held])
    return out


def main() -> None:
    cfg = load_config()
    saved = joblib.load(ROOT / cfg["paths"]["models"] / "gbm_set_a.joblib")
    x, y, rows = load_split(cfg, "train", "A")
    x_val, y_val, rows_val = load_split(cfg, "validation", "A")
    groups = [age_group(x["RIDAGEYR"]), x["female"].astype(int)]

    # The cut-off is the one from the main evaluation.
    score = saved["model"].predict_proba(x_val[saved["columns"]])[:, 1]
    calibrate, _ = choose_calibrator(score, y_val, cfg["seed"])
    cut = cut_for_specificity(y_val, calibrate(score), cfg["evaluation"]["target_specificity"])
    asked = ALWAYS_ASKED + COMMON_LABS + MORE_LABS
    model = RiskModel(saved["model"], saved["columns"], typical_values(x), x[RACE_COLUMNS].mean().to_dict(),
                      cfg["implausible"], cut, y.groupby(groups).mean(), rows_val[asked], y_val.to_numpy())
    joblib.dump(model, ROOT / cfg["paths"]["models"] / "app_model.joblib")

    table = {"Main model, all inputs and race": (calibrate(score), calibrate(score))}
    for name, keep in {"App, every field filled in": asked, "App, common labs only": ALWAYS_ASKED + COMMON_LABS,
                       "App, no lab results": ALWAYS_ASKED}.items():
        raw = model.raw_score(make_features(blank_out(rows_val, keep), "A", cfg["implausible"]))
        table[name] = (calibrate(raw), cross_calibrated(raw, y_val.to_numpy(), cfg["seed"]))
    table = pd.DataFrame({name: {
        "PR-AUC": f"{score_all(y_val, before)['pr_auc']:.3f}", "ROC-AUC": f"{score_all(y_val, before)['roc_auc']:.3f}",
        "Observed over expected, before": f"{calibration_stats(y_val, before)['observed_over_expected']:.2f}",
        "Observed over expected, after": f"{calibration_stats(y_val, after)['observed_over_expected']:.2f}",
        "Slope, after": f"{calibration_stats(y_val, after)['slope']:.2f}"} for name, (before, after) in table.items()}).T
    (ROOT / cfg["paths"]["reports"] / "app_check.md").write_text("\n".join([
        "# Demo app check\n",
        "Written by `python src/risk_score.py`. The app uses the main model but asks for fewer inputs, fills blanks with typical "
        "values for the person's age group and sex, and does not ask for race/ethnicity. This table shows what that costs on the "
        f"validation cycle, where {pct(y_val.mean())} have the CKD proxy.\n", markdown_table(table, "Version") + "\n",
        "Observed over expected above 1 means the risks are too low. Filling in blanks causes exactly that, so the app recalibrates "
        "for the set of fields that were filled in. The \"after\" columns are cross-validated.",
    ]) + "\n", encoding="utf-8")
    print(table.to_string())


if __name__ == "__main__":
    import risk_score  # so the saved class is importable as risk_score.RiskModel, not __main__.RiskModel

    risk_score.main()
