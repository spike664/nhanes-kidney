"""Gradient boosting: XGBoost and LightGBM on both feature sets.

Usage (from the project folder):
    python src/train_gbm.py

1. Random search, scored by PR-AUC in cross-validation on the training cycles only.
2. Refit the best settings on all training cycles, with early stopping on the validation cycle.
3. Per feature set, keep the algorithm with the better cross-validation score.

The validation cycle picks the number of trees, so validation scores are slightly optimistic for
these models. The test cycles are not touched.

Writes reports/metrics_gbm.json, reports/model_comparison.md and models/gbm_*.joblib.
"""
import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler

from metrics import bootstrap_ci, bootstrap_pr_auc_gain, roc_auc_by_route, score_all
from split import cv_folds, load_split
from utils import ROOT, load_config, markdown_table

# scale_pos_weight runs from 1 (no reweighting) to the full negative-to-positive ratio.
SPACE = {
    "xgboost": {
        "learning_rate": loguniform(0.01, 0.1), "max_depth": randint(2, 8), "min_child_weight": loguniform(1, 50),
        "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.3, 0.7), "reg_lambda": loguniform(0.1, 30),
        "reg_alpha": loguniform(0.001, 10), "gamma": uniform(0, 2), "balance": [0.0, 0.5, 1.0],
    },
    "lightgbm": {
        "learning_rate": loguniform(0.01, 0.1), "num_leaves": randint(4, 64), "min_child_samples": randint(10, 200),
        "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.3, 0.7), "reg_lambda": loguniform(0.1, 30),
        "reg_alpha": loguniform(0.001, 10), "balance": [0.0, 0.5, 1.0],
    },
}


def fit_model(algorithm: str, params: dict, x, y, x_stop, y_stop, cfg: dict):
    """Fit with early stopping on (x_stop, y_stop), judged by PR-AUC."""
    params = dict(params)
    ratio = float((y == 0).sum() / (y == 1).sum())
    params["scale_pos_weight"] = ratio ** params.pop("balance")
    trees, patience, seed = cfg["gbm"]["max_trees"], cfg["gbm"]["early_stopping_rounds"], cfg["seed"]
    if algorithm == "xgboost":
        model = xgb.XGBClassifier(**params, n_estimators=trees, early_stopping_rounds=patience, eval_metric="aucpr",
                                  tree_method="hist", random_state=seed, n_jobs=-1)
        return model.fit(x, y, eval_set=[(x_stop, y_stop)], verbose=False)
    model = lgb.LGBMClassifier(**params, n_estimators=trees, subsample_freq=1, metric="average_precision",
                               random_state=seed, n_jobs=-1, deterministic=True, force_row_wise=True, verbose=-1)
    return model.fit(x, y, eval_X=x_stop, eval_y=y_stop, callbacks=[lgb.early_stopping(patience, verbose=False)])


def n_trees(model) -> int:
    return int(model.best_iteration + 1 if isinstance(model, xgb.XGBClassifier) else model.best_iteration_)


def search(algorithm: str, x, y, folds, cfg: dict) -> tuple[dict, pd.DataFrame]:
    trials = []
    sampler = ParameterSampler(SPACE[algorithm], cfg["gbm"]["search_trials"], random_state=cfg["seed"])
    for params in sampler:
        scores = []
        for fit, held in folds:
            model = fit_model(algorithm, params, x.iloc[fit], y.iloc[fit], x.iloc[held], y.iloc[held], cfg)
            scores.append(average_precision_score(y.iloc[held], model.predict_proba(x.iloc[held])[:, 1]))
        trials.append({"params": params, "cv_pr_auc_mean": np.mean(scores), "cv_pr_auc_std": np.std(scores, ddof=1)})
    trials = pd.DataFrame(trials).sort_values("cv_pr_auc_mean", ascending=False, ignore_index=True)
    return trials.params[0], trials


def plain(params: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def main() -> None:
    cfg = load_config()
    seed, reports, models = cfg["seed"], ROOT / cfg["paths"]["reports"], ROOT / cfg["paths"]["models"]
    baseline = json.loads((reports / "metrics_baseline.json").read_text(encoding="utf-8"))["models"]
    results, table = {}, {}

    for key, name in [("age_sex", "Age and sex only"), ("logistic_a", "Logistic, Set A"), ("logistic_b", "Logistic, Set B")]:
        b = baseline[key]
        table[name] = {"cv": b["cv_train"]["pr_auc_mean"], **b["validation"], **b["validation_roc_auc_by_route"]}

    for feature_set in ("A", "B"):
        x, y, rows = load_split(cfg, "train", feature_set)
        x_val, y_val, rows_val = load_split(cfg, "validation", feature_set)
        folds = cv_folds(rows, seed)
        logistic = joblib.load(models / f"baseline_logistic_{feature_set.lower()}.joblib").predict_proba(x_val)[:, 1]
        fitted = {}
        for algorithm in SPACE:
            start = time.time()
            params, trials = search(algorithm, x, y, folds, cfg)
            model = fit_model(algorithm, params, x, y, x_val, y_val, cfg)
            score = model.predict_proba(x_val)[:, 1]
            fitted[algorithm] = model
            res = {
                "params": plain(params), "n_trees": n_trees(model),
                "cv_train": {k: float(trials.loc[0, k]) for k in ("cv_pr_auc_mean", "cv_pr_auc_std")},
                "validation": score_all(y_val, score), "validation_ci95": bootstrap_ci(y_val, score, seed),
                "validation_pr_auc_gain_over_logistic": bootstrap_pr_auc_gain(y_val, score, logistic, seed),
                "validation_roc_auc_by_route": roc_auc_by_route(rows_val, score),
            }
            results[f"{algorithm}_{feature_set.lower()}"] = res
            label = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}[algorithm]
            table[f"{label}, Set {feature_set}"] = {"cv": res["cv_train"]["cv_pr_auc_mean"], **res["validation"],
                                                    **res["validation_roc_auc_by_route"]}
            print(f"{algorithm} {feature_set}: cv {res['cv_train']['cv_pr_auc_mean']:.4f}, validation "
                  f"{res['validation']['pr_auc']:.4f}, {res['n_trees']} trees, {time.time() - start:.0f}s", flush=True)
        best = max(SPACE, key=lambda a: results[f"{a}_{feature_set.lower()}"]["cv_train"]["cv_pr_auc_mean"])
        joblib.dump({"model": fitted[best], "algorithm": best, "feature_set": feature_set, "columns": list(x.columns)},
                    models / f"gbm_set_{feature_set.lower()}.joblib")
        results[f"selected_{feature_set.lower()}"] = best

    (reports / "metrics_gbm.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    table = pd.DataFrame(table).T.round(3)
    table.columns = ["PR-AUC (CV on train)", "PR-AUC", "ROC-AUC", "Recall at 90% specificity", "Recall at 40% precision",
                     "ROC-AUC, low eGFR", "ROC-AUC, albuminuria only"]
    gains = {k: v["validation_pr_auc_gain_over_logistic"] for k, v in results.items() if isinstance(v, dict)}
    (reports / "model_comparison.md").write_text("\n".join([
        "# Model comparison\n",
        "Written by `python src/train_gbm.py`. Trained on 2005-2014. Except for the first column, scores are on the "
        f"validation cycle (2015-2016), where {y_val.mean():.1%} have the CKD proxy. That is also the PR-AUC of random guessing.\n",
        markdown_table(table, "Model") + "\n",
        "The boosted models use the validation cycle to choose the number of trees, and the best of "
        f"{cfg['gbm']['search_trials']} settings per algorithm was chosen by cross-validation. Both make their scores slightly optimistic.\n",
        "PR-AUC gain over logistic regression on the same features, with a paired 95% interval:\n",
        *[f"- {k}: {g['gain']:+.3f} ({g['ci95'][0]:+.3f} to {g['ci95'][1]:+.3f})" for k, g in gains.items()],
        f"\nSelected by cross-validation: {results['selected_a']} for Set A, {results['selected_b']} for Set B.",
    ]) + "\n", encoding="utf-8")
    print(table.to_string())
    print(json.dumps(gains, indent=1))


if __name__ == "__main__":
    main()
