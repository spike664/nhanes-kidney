"""Turn the cohort table into model inputs.

Set A (strict screening) has no BUN. Set B is Set A plus BUN.

Every feature is listed by name below, so a new column in the cohort can never slip in.
Nothing here is fitted on data. Imputation and scaling live in `linear_preprocessor`,
which is fitted inside a Pipeline on the training cycles only.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

BUN = "LBXSBU"

# Taken from the cohort as they are.
NUMERIC = [
    "RIDAGEYR", "INDFMPIR", "DMDEDUC2", "BMXBMI", "BMXHT", "systolic_bp", "diastolic_bp", "pulse",
    "LBXSUA", "LBXSGL", "LBXSAL", "LBXSGB", "LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSGTSI", "LBXSLDSI", "LBXSTB",
    "LBXSCA", "LBXSPH", "LBXSNASI", "LBXSKSI", "LBXSCLSI", "LBXSC3SI", "LBXSIR",
    "LBXGH", "LBDHDD", "LBXWBCSI", "LBXLYPCT", "LBXMOPCT", "LBXEOPCT", "LBXBAPCT", "LBXRBCSI", "LBXHGB",
    "LBXMCVSI", "LBXMC", "LBXRDW", "LBXPLTSI", "LBXMPSI", "drinks_per_day",
]
FLAGS = ["insulin", "hypertension_dx", "bp_meds", "high_cholesterol_dx", "cholesterol_meds", "heart_failure",
         "coronary_disease", "angina", "heart_attack", "stroke"]

# Built here.
DERIVED_NUMERIC = ["pulse_pressure", "non_hdl_cholesterol", "waist_to_height"]
DERIVED_FLAGS = ["female", "diabetes", "former_smoker", "current_smoker"]
RACE = {1: "race_mexican_american", 2: "race_other_hispanic", 3: "race_white", 4: "race_black", 5: "race_other"}

# For the linear model only.
LOG_COLUMNS = ["LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSGTSI", "LBXSLDSI", "LBXSTB", "LBXSGL", "LBXWBCSI", BUN]
INDICATOR_COLUMNS = ["INDFMPIR", "waist_to_height", "systolic_bp", "pulse", "drinks_per_day"]

# Names for people to read, in charts and in the app.
NAMES = {
    "RIDAGEYR": "Age", "INDFMPIR": "Income ratio", "DMDEDUC2": "Education level", "BMXBMI": "BMI", "BMXHT": "Height",
    "systolic_bp": "Systolic BP", "diastolic_bp": "Diastolic BP", "pulse": "Pulse", "pulse_pressure": "Pulse pressure",
    "LBXSUA": "Uric acid", "LBXSGL": "Glucose", "LBXSAL": "Albumin (blood)", "LBXSGB": "Globulin", "LBXSATSI": "ALT",
    "LBXSASSI": "AST", "LBXSAPSI": "Alkaline phosphatase", "LBXSGTSI": "GGT", "LBXSLDSI": "LDH", "LBXSTB": "Bilirubin",
    "LBXSCA": "Calcium", "LBXSPH": "Phosphorus", "LBXSNASI": "Sodium", "LBXSKSI": "Potassium", "LBXSCLSI": "Chloride",
    "LBXSC3SI": "Bicarbonate", "LBXSIR": "Iron", "LBXGH": "HbA1c", "LBDHDD": "HDL", "non_hdl_cholesterol": "Non-HDL cholesterol",
    "LBXWBCSI": "White cells", "LBXLYPCT": "Lymphocytes %", "LBXMOPCT": "Monocytes %", "LBXEOPCT": "Eosinophils %",
    "LBXBAPCT": "Basophils %", "LBXRBCSI": "Red cells", "LBXHGB": "Hemoglobin", "LBXMCVSI": "MCV", "LBXMC": "MCHC",
    "LBXRDW": "RDW", "LBXPLTSI": "Platelets", "LBXMPSI": "Platelet volume", "drinks_per_day": "Drinks per day",
    "waist_to_height": "Waist-to-height ratio", "insulin": "Insulin", "hypertension_dx": "Diagnosed hypertension",
    "bp_meds": "BP medication", "high_cholesterol_dx": "High cholesterol", "cholesterol_meds": "Cholesterol medication",
    "heart_failure": "Heart failure", "coronary_disease": "Coronary disease", "angina": "Angina", "heart_attack": "Heart attack",
    "stroke": "Stroke", "female": "Female", "diabetes": "Diabetes", "former_smoker": "Former smoker",
    "current_smoker": "Current smoker", "race_mexican_american": "Mexican American", "race_other_hispanic": "Other Hispanic",
    "race_white": "Non-Hispanic White", "race_black": "Non-Hispanic Black", "race_other": "Other race, incl. Asian",
}


def feature_names(feature_set: str, race: bool = True) -> list[str]:
    if feature_set not in ("A", "B"):
        raise ValueError(f"unknown feature set {feature_set!r}")
    names = NUMERIC + DERIVED_NUMERIC + FLAGS + DERIVED_FLAGS
    names += list(RACE.values()) if race else []
    return names + [BUN] if feature_set == "B" else names


def drop_implausible(df: pd.DataFrame, limits: dict[str, list]) -> pd.DataFrame:
    df = df.copy()
    for col, (low, high) in limits.items():
        bad = pd.Series(False, index=df.index)
        if low is not None:
            bad |= df[col] < low
        if high is not None:
            bad |= df[col] > high
        df[col] = df[col].mask(bad)
    return df


def make_features(cohort: pd.DataFrame, feature_set: str, limits: dict[str, list], race: bool = True) -> pd.DataFrame:
    """Model inputs as floats. Missing values stay missing."""
    df = drop_implausible(cohort, limits)
    df["pulse_pressure"] = df["systolic_bp"] - df["diastolic_bp"]
    df["non_hdl_cholesterol"] = df["LBXTC"] - df["LBDHDD"]
    df["waist_to_height"] = df["BMXWAIST"] / df["BMXHT"]
    df["female"] = (df["RIAGENDR"] == 2).astype(float)

    high_hba1c = (df["LBXGH"] >= 6.5).astype(float).where(df["LBXGH"].notna())
    df["diabetes"] = df[["diabetes_dx"]].assign(high_hba1c=high_hba1c).max(axis=1)  # known "yes" from either source

    for name, level in [("former_smoker", 1), ("current_smoker", 2)]:
        df[name] = (df["smoking"] == level).astype(float).where(df["smoking"].notna())
    for code, name in RACE.items():
        df[name] = (df["RIDRETH1"] == code).astype(float)
    return df[feature_names(feature_set, race)].astype(float)


def linear_preprocessor(columns: list[str]) -> ColumnTransformer:
    """Log, impute, scale and flag missing values, for models that need it. Boosted trees do not."""
    flags = [c for c in columns if c in FLAGS + DERIVED_FLAGS + list(RACE.values())]
    logged = [c for c in columns if c in LOG_COLUMNS]
    numeric = [c for c in columns if c not in flags + logged]
    indicators = [c for c in columns if c in INDICATOR_COLUMNS]
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    steps = [
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("logged", make_pipeline(log, SimpleImputer(strategy="median"), StandardScaler()), logged),
        ("flags", SimpleImputer(strategy="most_frequent"), flags),
        ("was_missing", MissingIndicator(features="all"), indicators),
    ]
    return ColumnTransformer([s for s in steps if s[2]], verbose_feature_names_out=False)
