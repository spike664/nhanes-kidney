"""Robustness checks: what happens when inputs are removed, and how stable is training?

Usage (from the project folder):
    python src/ablation.py

Uses cross-validation on the training cycles and the validation cycle. The test cycles are not used.
Each variant is trained with 5 seeds, which also reshuffle the folds. Settings are those found for
the full feature set, so variants are not re-tuned.

Writes reports/ablations.md and reports/metrics_ablations.json.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate import cut_for_specificity, decide, subgroup_labels
from explain import GROUPS
from metrics import bootstrap_pr_auc_gain, roc_auc_by_route
from split import cv_folds, load_split
from train_gbm import fit_model
from utils import ROOT, load_config, markdown_table, pct

SEEDS = [42, 43, 44, 45, 46]
QUESTIONNAIRE = ["INDFMPIR", "DMDEDUC2", "drinks_per_day", "former_smoker", "current_smoker", "diabetes", "insulin",
                 "hypertension_dx", "bp_meds", "high_cholesterol_dx", "cholesterol_meds", "heart_failure",
                 "coronary_disease", "angina", "heart_attack", "stroke"]
BLOOD_TESTS = [c for g in ("Uric acid", "Blood count", "Electrolytes and minerals", "Blood proteins", "Liver and enzymes")
               for c in GROUPS[g]] + ["LBXGH", "LBXSGL", "LBDHDD", "non_hdl_cholesterol", "diabetes"]
# name: (feature set, columns removed)
VARIANTS = {
    "Set A (reference)": ("A", []),
    "Set B (adds BUN)": ("B", []),
    "Without race/ethnicity": ("A", GROUPS["Race/ethnicity"]),
    "Without questionnaire answers": ("A", QUESTIONNAIRE),
    "Without blood tests": ("A", BLOOD_TESTS),
    "Without uric acid and phosphorus": ("A", ["LBXSUA", "LBXSPH"]),
    "Without RDW": ("A", ["LBXRDW"]),
    "Without drifting labs": ("A", ["LBXRDW", "LBXPLTSI", "LBXMC", "LBXSTB", "LBXSCLSI", "LBXSNASI", "LBXSC3SI"]),
    "Without bicarbonate": ("A", ["LBXSC3SI"]),
    "Without LDH": ("A", ["LBXSLDSI"]),
}
REFERENCE = "Set A (reference)"

# Written after reading the results. Check it again if the numbers change.
NOTES = """## What we take from this

- **Race/ethnicity is not needed.** Removing it changes PR-AUC by less than the seed-to-seed spread, and sensitivity per group moves by \
one point or less. The gaps between groups are therefore not caused by the race inputs, and dropping them does not close the gaps either.
- **Blood tests carry real information.** Without them PR-AUC falls from 0.61 to 0.52 in cross-validation. That is still well above \
age and sex alone (0.42), so a questionnaire, a tape measure and a blood pressure cuff already go some way.
- **Questionnaire answers add little** once the measurements are there (about 0.01).
- **Uric acid and phosphorus matter** (about 0.03, similar to what BUN adds). Both are cleared by the kidneys, so part of the \
performance of Set A comes from indirect kidney signals. Without them the model still reaches 0.58.
- **BUN adds 0.03**, all of it for low eGFR and none for albuminuria.
- **Labs that drift between cycles can stay.** Removing them does not improve the validation cycle, and it costs a little in \
cross-validation. The same goes for bicarbonate, RDW and LDH one at a time. The drift in 2017-2023 is larger than in the \
validation cycle, so this check cannot rule out a cost there.
- **Training is stable.** Five seeds give a standard deviation of about 0.002 in PR-AUC.

The main model stays as it was when the test set was opened. A version without race/ethnicity would be the better choice for any \
future work."""


def run_variant(feature_set: str, removed: list[str], params: dict, cfg: dict) -> dict:
    """Out-of-fold predictions on the training cycles and predictions on validation, one row per seed."""
    x, y, rows = load_split(cfg, "train", feature_set)
    x_val, y_val, _ = load_split(cfg, "validation", feature_set)
    x, x_val = x.drop(columns=removed), x_val.drop(columns=removed)
    fold_scores, oof, val = [], np.zeros((len(SEEDS), len(x))), np.zeros((len(SEEDS), len(x_val)))
    for s, seed in enumerate(SEEDS):
        seeded = {**cfg, "seed": seed}
        scores = []
        for fit, held in cv_folds(rows, seed):
            model = fit_model("lightgbm", params, x.iloc[fit], y.iloc[fit], x.iloc[held], y.iloc[held], seeded)
            oof[s, held] = model.predict_proba(x.iloc[held])[:, 1]
            scores.append(average_precision_score(y.iloc[held], oof[s, held]))
        fold_scores.append(scores)
        val[s] = fit_model("lightgbm", params, x, y, x_val, y_val, seeded).predict_proba(x_val)[:, 1]
    return {"n_features": x.shape[1], "folds": np.array(fold_scores), "oof": oof, "val": val}


def sensitivity_by_group(rows: pd.DataFrame, oof: np.ndarray, specificity: float) -> dict[str, float]:
    """Sensitivity at one shared cut-off, averaged over seeds, from out-of-fold predictions."""
    y, labels, out = rows.ckd_proxy.to_numpy(), subgroup_labels(rows)["Race/ethnicity"], []
    for p in oof:
        cut = cut_for_specificity(y, p, specificity)
        out.append({g: decide(y[m], p[m], cut)["sensitivity"] for g in sorted(labels.unique())
                    for m in [(labels == g).to_numpy()]})
    return pd.DataFrame(out).mean().to_dict()


def main() -> None:
    cfg = load_config()
    reports = ROOT / cfg["paths"]["reports"]
    tuned = json.loads((reports / "metrics_gbm.json").read_text(encoding="utf-8"))
    _, _, rows = load_split(cfg, "train", "A")
    _, y_val, rows_val = load_split(cfg, "validation", "A")
    runs = {}
    for name, (feature_set, removed) in VARIANTS.items():
        runs[name] = run_variant(feature_set, removed, tuned[f"lightgbm_{feature_set.lower()}"]["params"], cfg)
        print(f"{name}: cv {runs[name]['folds'].mean():.4f}", flush=True)

    base, results = runs[REFERENCE], {}
    for name, r in runs.items():
        gain = r["folds"] - base["folds"]  # same folds for every variant, so differences are paired
        seeds_val = [average_precision_score(y_val, p) for p in r["val"]]
        route = roc_auc_by_route(rows_val, r["val"].mean(axis=0))
        results[name] = {
            "n_features": r["n_features"], "cv_pr_auc": float(r["folds"].mean()),
            "cv_change": float(gain.mean()), "cv_change_by_seed": [float(v) for v in gain.mean(axis=1)],
            "folds_better": int((gain > 0).sum()), "folds": int(gain.size),
            "validation_pr_auc_mean": float(np.mean(seeds_val)), "validation_pr_auc_std": float(np.std(seeds_val, ddof=1)),
            "validation_change": bootstrap_pr_auc_gain(y_val, r["val"].mean(axis=0), base["val"].mean(axis=0), cfg["seed"]),
            "validation_roc_auc_by_route": route,
        }
    target = cfg["evaluation"]["target_specificity"]
    race = {name: sensitivity_by_group(rows, runs[name]["oof"], target) for name in (REFERENCE, "Without race/ethnicity")}

    stability = {
        "cv_pr_auc_by_seed": [float(v) for v in base["folds"].mean(axis=1)],
        "validation_pr_auc_by_seed": [float(average_precision_score(y_val, p)) for p in base["val"]],
        "validation_roc_auc_by_seed": [float(roc_auc_score(y_val, p)) for p in base["val"]],
    }
    (reports / "metrics_ablations.json").write_text(json.dumps(
        {"seeds": SEEDS, "variants": results, "stability": stability, "sensitivity_by_race": race}, indent=2) + "\n", encoding="utf-8")

    table = pd.DataFrame({k: {
        "Features": v["n_features"], "CV PR-AUC": f"{v['cv_pr_auc']:.3f}",
        "Change": "" if k == REFERENCE else f"{v['cv_change']:+.4f}",
        "Range over seeds": "" if k == REFERENCE else f"{min(v['cv_change_by_seed']):+.4f} to {max(v['cv_change_by_seed']):+.4f}",
        "Folds better": "" if k == REFERENCE else f"{v['folds_better']} of {v['folds']}",
        "Validation PR-AUC": f"{v['validation_pr_auc_mean']:.3f}",
        "Validation change (95% interval)": "" if k == REFERENCE else
        f"{v['validation_change']['gain']:+.3f} ({v['validation_change']['ci95'][0]:+.3f} to {v['validation_change']['ci95'][1]:+.3f})",
        "ROC-AUC, low eGFR": f"{v['validation_roc_auc_by_route']['low_egfr']:.3f}",
        "ROC-AUC, albuminuria only": f"{v['validation_roc_auc_by_route']['albuminuria_only']:.3f}"} for k, v in results.items()}).T
    spread = pd.DataFrame({k: {"Mean": f"{np.mean(v):.4f}", "SD": f"{np.std(v, ddof=1):.4f}", "Min": f"{min(v):.4f}",
                               "Max": f"{max(v):.4f}"} for k, v in stability.items()}).T
    spread.index = ["PR-AUC, cross-validation", "PR-AUC, validation", "ROC-AUC, validation"]
    race_table = pd.DataFrame(race).map(pct)

    (reports / "ablations.md").write_text("\n".join([
        "# Robustness and ablations\n",
        "Written by `python src/ablation.py`. LightGBM, 5 seeds, 5 folds each. Uses the training and validation cycles only, so the "
        "test result stays a one-time check. Variants keep the settings tuned for the full set.\n",
        "## Removing inputs\n", markdown_table(table, "Variant") + "\n",
        "Change is the average difference in PR-AUC from Set A on the same folds. Validation changes compare predictions averaged over seeds.\n",
        "## Stability of Set A over 5 seeds\n", markdown_table(spread, "Measure") + "\n",
        "## Sensitivity by race/ethnicity, with and without the race inputs\n",
        f"Out-of-fold predictions on the training cycles, one shared cut-off at {target:.0%} specificity.\n",
        markdown_table(race_table, "Group") + "\n",
        NOTES,
    ]) + "\n", encoding="utf-8")
    print(table.to_string(), "\n\n", spread.to_string(), "\n\n", race_table.to_string(), sep="")


if __name__ == "__main__":
    main()
