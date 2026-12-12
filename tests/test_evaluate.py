import numpy as np
import pandas as pd
import pytest

from evaluate import Calibrator, calibration_stats, choose_calibrator, cut_for_specificity, decide, net_benefit, wilson

Y = np.array([0, 0, 0, 0, 1, 1])
P = np.array([0.1, 0.2, 0.3, 0.8, 0.4, 0.9])


def test_decide_by_hand():
    d = decide(Y, P, 0.4)
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (2, 1, 0, 3)
    assert d["sensitivity"] == 1 and d["specificity"] == 0.75 and d["ppv"] == pytest.approx(2 / 3)


def test_cut_reaches_the_target_specificity():
    assert cut_for_specificity(Y, P, 0.75) == 0.4
    assert decide(Y, P, cut_for_specificity(Y, P, 0.75))["specificity"] == 0.75
    assert decide(Y, P, cut_for_specificity(Y, P, 1.0))["specificity"] == 1


def test_net_benefit_by_hand():
    # 2 true and 1 false positive in 6 people, at odds 0.25 / 0.75.
    assert net_benefit(Y, np.ones(6), [0.25])[0] == pytest.approx(2 / 6 - 4 / 6 / 3)
    assert net_benefit(Y, P, [0.35])[0] == pytest.approx(2 / 6 - 1 / 6 * 0.35 / 0.65)


def test_wilson_matches_a_known_interval():
    low, high = wilson(8, 10)
    assert low == pytest.approx(0.490, abs=0.001) and high == pytest.approx(0.943, abs=0.001)


def test_calibration_repairs_distorted_scores():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 4, 5000)
    y = (rng.random(5000) < p).astype(int)
    distorted = p / (p + (1 - p) / 5)  # what class weighting does to probabilities
    best, losses = choose_calibrator(distorted, y, 42)
    assert best.method != "none" and losses[best.method] < losses["none"]
    stats = calibration_stats(y, Calibrator("platt").fit(distorted, y)(distorted))
    assert stats["observed_over_expected"] == pytest.approx(1, abs=0.01)
    assert stats["slope"] == pytest.approx(1, abs=0.01)
