"""Scoring shared by every model, so all results are computed the same way."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def recall_at_specificity(y, score, specificity: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return float(tpr[fpr <= 1 - specificity + 1e-9].max())


def recall_at_precision(y, score, precision: float) -> float:
    """Highest recall among thresholds that reach the given precision. 0 if none does."""
    p, r, _ = precision_recall_curve(y, score)
    return float(r[p >= precision - 1e-9].max())


def score_all(y, score) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_90_specificity": recall_at_specificity(y, score),
        "recall_at_40_precision": recall_at_precision(y, score, 0.40),
    }


def bootstrap_ci(y, score, seed: int, n: int = 1000) -> dict[str, list[float]]:
    """95% percentile intervals for PR-AUC and ROC-AUC, resampling people."""
    y, score, rng = np.asarray(y), np.asarray(score), np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        draws.append((average_precision_score(y[i], score[i]), roc_auc_score(y[i], score[i])))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {"pr_auc": [float(low[0]), float(high[0])], "roc_auc": [float(low[1]), float(high[1])]}


def roc_auc_by_route(rows: pd.DataFrame, score) -> dict[str, float]:
    """ROC-AUC for each way of being positive, against people with neither finding."""
    score = np.asarray(score)
    healthy = (rows["ckd_proxy"] == 0).to_numpy()
    routes = {"low_egfr": (rows["low_egfr"] == 1).to_numpy(),
              "albuminuria_only": ((rows["low_egfr"] == 0) & (rows["albuminuria"] == 1)).to_numpy()}
    return {name: float(roc_auc_score(pos[healthy | pos], score[healthy | pos])) for name, pos in routes.items()}


def bootstrap_pr_auc_gain(y, new, old, seed: int, n: int = 1000) -> dict:
    """PR-AUC of `new` minus `old` on the same people, with a paired 95% interval."""
    y, new, old, rng = np.asarray(y), np.asarray(new), np.asarray(old), np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        draws.append(average_precision_score(y[i], new[i]) - average_precision_score(y[i], old[i]))
    return {"gain": float(average_precision_score(y, new) - average_precision_score(y, old)),
            "ci95": [float(v) for v in np.percentile(draws, [2.5, 97.5])]}
