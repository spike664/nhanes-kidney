"""Build the files the demo app runs on, and measure what its simplifications cost.

Usage (from the project folder):
    python src/risk_score.py          # about 3 minutes

Writes app/model/ and reports/app_check.md. Uses the training and validation cycles only.

The right calibration depends on which blood tests were filled in. We fit it on the validation cycle for many
random combinations, then summarise the results in one formula, so the app ships without any survey records.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

from app_model import (ALWAYS_ASKED, COHORT_COLUMNS, COMMON_LABS, LABS, MORE_LABS, RACE_COLUMNS, RiskModel, age_group,
                       lab_design, typical_values)
from evaluate import Calibrator, calibration_stats, choose_calibrator, cut_for_specificity
from features import make_features
from metrics import score_all
from split import load_split
from utils import ROOT, load_config, markdown_table, pct

FOLDER = ROOT / "app" / "model"
COMBINATIONS, HELD_OUT = 1500, 300


def blank_out(rows: pd.DataFrame, keep: list[str]) -> pd.DataFrame:
    """The cohort as the app would see it if only `keep` had been filled in."""
    asked = rows[list(keep)].copy()
    if {"BMXWT", "BMXHT"} <= set(keep):
        asked["BMXBMI"] = rows["BMXWT"] / (rows["BMXHT"] / 100) ** 2
    if {"LBXSTP", "LBXSAL"} <= set(keep):
        asked["LBXSGB"] = rows["LBXSTP"] - rows["LBXSAL"]
    return asked.reindex(columns=COHORT_COLUMNS)


def cross_calibrated(score: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Recalibrated risks where nobody is scored by a calibration they helped to fit."""
    out = np.zeros(len(y))
    for fit, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(score, y):
        out[held] = Calibrator("platt").fit(score[fit], y[fit])(score[held])
    return out


def random_labs(rng: np.random.Generator, n: int) -> list[list[str]]:
    """Combinations from empty to full. Half have common tests only, as most people will."""
    out = []
    for i in range(n):
        share = [rng.random()] * len(COMMON_LABS) + [rng.random() if i % 2 else 0.0] * len(MORE_LABS)
        out.append([lab for lab, s in zip(LABS, share) if rng.random() < s])
    return out


def fit_calibration(model: RiskModel, rows: pd.DataFrame, y: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    """The calibration formula, and its error on combinations it was not fitted on."""
    combos = random_labs(np.random.default_rng(seed), COMBINATIONS)
    exact = []
    for labs in combos:
        score = model.raw_score(make_features(blank_out(rows, ALWAYS_ASKED + labs), "A", model.limits))
        fit = Calibrator("platt").fit(score, y).model
        exact.append([fit.intercept_[0], fit.coef_[0, 0]])
    exact, design = np.array(exact), np.array([lab_design(labs) for labs in combos])

    def solve(d, target):
        ridge = Ridge(alpha=0.01).fit(d[:, 1:], target)
        return np.vstack([ridge.intercept_, ridge.coef_.T])

    z = np.linspace(-4.6, 2.2, 90)  # raw scores from 1% to 90%
    guess, truth = (1 / (1 + np.exp(-(c[:, :1] + c[:, 1:] * z)))
                    for c in (design[-HELD_OUT:] @ solve(design[:-HELD_OUT], exact[:-HELD_OUT]), exact[-HELD_OUT:]))
    error = np.abs(guess - truth)
    return solve(design, exact), {"mean": float(error.mean()), "worst": float(error.max())}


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
    asked = ALWAYS_ASKED + LABS
    typical = typical_values(x)
    settings = {
        "cut_off": float(cut), "limits": cfg["implausible"], "race_mix": x[RACE_COLUMNS].mean().to_dict(),
        "groups": [[g, int(female)] for g, female in typical.index],
        "group_rates": y.groupby(groups).mean().reindex(typical.index).tolist(),
        "typical": typical.drop(columns=RACE_COLUMNS).to_dict("list"), "calibration": np.zeros((len(lab_design([])), 2)).tolist(),
    }
    model = RiskModel(saved["model"].booster_, settings)
    calibration, error = fit_calibration(model, rows_val, y_val.to_numpy(), cfg["seed"])
    model = RiskModel(saved["model"].booster_, settings | {"calibration": calibration.tolist()})
    model.save(FOLDER)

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
        "for the set of fields that were filled in. The \"after\" columns are cross-validated.\n",
        f"The app does this with one formula fitted on {COMBINATIONS:,} random combinations of blood tests. On {HELD_OUT} combinations "
        f"held out from the fit, its risks differ from an exact recalibration by {100 * error['mean']:.1f} percentage points on "
        f"average and {100 * error['worst']:.1f} at most.",
    ]) + "\n", encoding="utf-8")
    print(table.to_string(), error, sep="\n")


if __name__ == "__main__":
    main()
