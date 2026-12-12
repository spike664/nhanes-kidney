import numpy as np
import pandas as pd
import pytest

from metrics import (bootstrap_ci, bootstrap_pr_auc_gain, recall_at_precision, recall_at_specificity,
                     roc_auc_by_route, score_all)

Y = np.array([0] * 10 + [1] * 5)


def test_perfect_scores():
    assert score_all(Y, Y.astype(float)) == pytest.approx(
        {"pr_auc": 1, "roc_auc": 1, "recall_at_90_specificity": 1, "recall_at_40_precision": 1})


def test_recall_at_specificity_by_hand():
    # One negative may score above the threshold. The two positives below the second negative are missed.
    score = np.array([0.95, 0.5] + [0.1] * 8 + [0.9, 0.8, 0.7, 0.4, 0.3])
    assert recall_at_specificity(Y, score, 0.90) == pytest.approx(3 / 5)


def test_recall_at_precision_by_hand():
    score = np.array([0.95, 0.5] + [0.1] * 8 + [0.9, 0.8, 0.7, 0.4, 0.3])
    assert recall_at_precision(Y, score, 0.75) == pytest.approx(3 / 5)
    assert recall_at_precision(Y, score, 0.99) == 0


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    score = y + rng.normal(0, 1, 500)
    ci = bootstrap_ci(y, score, seed=42, n=200)
    for name, value in score_all(y, score).items():
        if name in ci:
            assert ci[name][0] < value < ci[name][1]


def test_routes_are_scored_against_healthy_people_only():
    rows = pd.DataFrame({"ckd_proxy": [0, 0, 1, 1], "low_egfr": [0, 0, 1, 0], "albuminuria": [0, 0, 1, 1]})
    assert roc_auc_by_route(rows, [0.2, 0.4, 0.9, 0.1]) == {"low_egfr": 1.0, "albuminuria_only": 0.0}


def test_paired_gain():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    weak, strong = y + rng.normal(0, 3, 400), y + rng.normal(0, 0.3, 400)
    assert bootstrap_pr_auc_gain(y, weak, weak, 42, 50) == {"gain": 0, "ci95": [0, 0]}
    assert bootstrap_pr_auc_gain(y, strong, weak, 42, 200)["ci95"][0] > 0
