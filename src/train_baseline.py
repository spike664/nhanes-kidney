"""Baseline models: the numbers that more complex models have to beat.

Usage (from the project folder):
    python src/train_baseline.py

Trains on 2005-2014 and scores 2015-2016. The test cycles are not touched.
Writes reports/metrics_baseline.json and models/baseline_*.joblib.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from features import linear_preprocessor
from metrics import bootstrap_ci, roc_auc_by_route, score_all
from split import cv_folds, load_split
from utils import ROOT, load_config

# name: (description, feature set, columns or None for all)
MODELS = {
    "age_sex": ("Logistic regression, age and sex only", "A", ["RIDAGEYR", "female"]),
    "logistic_a": ("Logistic regression, Set A (no BUN)", "A", None),
    "logistic_b": ("Logistic regression, Set B (with BUN)", "B", None),
}


def build_model(columns: list[str], seed: int) -> Pipeline:
    return make_pipeline(linear_preprocessor(columns),
                         LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed))


def cross_validate(x: pd.DataFrame, y: pd.Series, folds: list, seed: int) -> dict[str, float]:
    scores = []
    for fit, held in folds:
        model = build_model(list(x.columns), seed).fit(x.iloc[fit], y.iloc[fit])
        scores.append(score_all(y.iloc[held], model.predict_proba(x.iloc[held])[:, 1]))
    scores = pd.DataFrame(scores)
    return {f"{m}_{stat}": float(getattr(scores[m], stat)()) for m in ("pr_auc", "roc_auc") for stat in ("mean", "std")}


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    out, coefs = {}, None
    for name, (description, feature_set, columns) in MODELS.items():
        x, y, rows = load_split(cfg, "train", feature_set)
        x_val, y_val, rows_val = load_split(cfg, "validation", feature_set)
        columns = columns or list(x.columns)
        model = build_model(columns, seed).fit(x[columns], y)
        score = model.predict_proba(x_val[columns])[:, 1]
        out[name] = {
            "description": description, "n_features": len(columns),
            "cv_train": cross_validate(x[columns], y, cv_folds(rows, seed), seed),
            "validation": score_all(y_val, score),
            "validation_ci95": bootstrap_ci(y_val, score, seed),
            "validation_roc_auc_by_route": roc_auc_by_route(rows_val, score),
        }
        joblib.dump(model, ROOT / cfg["paths"]["models"] / f"baseline_{name}.joblib")
        if name == "logistic_a":
            coefs = pd.Series(model[-1].coef_[0], index=model[0].get_feature_names_out())

    result = {"trained_on": cfg["split"]["train"], "scored_on": cfg["split"]["validation"],
              "validation_prevalence": float(np.mean(y_val)), "seed": seed, "models": out}
    path = ROOT / cfg["paths"]["reports"] / "metrics_baseline.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    table = pd.DataFrame({k: {**v["validation"], "cv_pr_auc": v["cv_train"]["pr_auc_mean"],
                              "cv_roc_auc": v["cv_train"]["roc_auc_mean"], **v["validation_roc_auc_by_route"]}
                          for k, v in out.items()}).T
    print(f"Validation prevalence (PR-AUC of random guessing): {np.mean(y_val):.3f}\n")
    print(table.round(3).T.to_string())
    print("\n95% intervals:", {k: {m: np.round(c, 3).tolist() for m, c in v["validation_ci95"].items()} for k, v in out.items()})
    print("\nLargest Set A coefficients (per SD for numeric features):")
    print(coefs.sort_values(key=abs, ascending=False).head(15).round(2).to_string())


if __name__ == "__main__":
    main()
