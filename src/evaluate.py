"""Final evaluation on the held-out test cycles.

Usage (from the project folder):
    python src/evaluate.py --rehearse   # dry run on the validation cycle, saved to a temporary folder
    python src/evaluate.py              # the real run on the test cycles

Calibration and the cut-off are both set on the validation cycle. Nothing is fitted or chosen here
with test data. Writes reports/metrics_final.json, reports/evaluation.md and reports/figures/eval_*.png.
"""
import argparse
import json
import tempfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from metrics import bootstrap_ci, bootstrap_pr_auc_gain, roc_auc_by_route, score_all
from split import load_split
from utils import ROOT, load_config, markdown_table, pct

INK, MUTED, GRID, GREY = "#191919", "#666666", "#e7e7e7", "#9c9c9c"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MODELS = {  # key: (file, feature set, label, colour)
    "lightgbm_a": ("gbm_set_a", "A", "LightGBM, Set A", BLUE),
    "lightgbm_b": ("gbm_set_b", "B", "LightGBM, Set B (with BUN)", AQUA),
    "logistic_a": ("baseline_logistic_a", "A", "Logistic, Set A", ORANGE),
    "logistic_b": ("baseline_logistic_b", "B", "Logistic, Set B (with BUN)", None),
    "age_sex": ("baseline_age_sex", "A", "Age and sex only", GREY),
}


# ---------- calibration ----------

def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Calibrator:
    """Maps raw scores to probabilities: "none", "platt" (logistic on the logit) or "isotonic"."""

    def __init__(self, method: str):
        self.method = method

    def fit(self, score, y):
        if self.method == "platt":
            self.model = LogisticRegression(alpha=1e-6).fit(logit(score).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(score, y)
        return self

    def __call__(self, score):
        if self.method == "platt":
            return self.model.predict_proba(logit(score).reshape(-1, 1))[:, 1]
        return self.model.predict(score) if self.method == "isotonic" else np.asarray(score, float)


def choose_calibrator(score, y, seed: int) -> tuple[Calibrator, dict]:
    """Pick the method with the lowest cross-validated log loss on the validation cycle."""
    score, y = np.asarray(score), np.asarray(y)
    losses = {}
    for method in ("none", "platt", "isotonic"):
        out = np.zeros(len(y))
        for fit, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(score, y):
            out[held] = Calibrator(method).fit(score[fit], y[fit])(score[held])
        losses[method] = float(log_loss(y, np.clip(out, 1e-6, 1 - 1e-6)))
    best = min(losses, key=losses.get)
    return Calibrator(best).fit(score, y), losses


def calibration_stats(y, p) -> dict[str, float]:
    """Slope 1 and intercept 0 are ideal. Observed over expected above 1 means risk is underestimated."""
    fit = LogisticRegression(alpha=1e-6).fit(logit(p).reshape(-1, 1), y)
    return {"brier": float(brier_score_loss(y, p)), "brier_of_constant_rate": float(np.mean(y) * (1 - np.mean(y))),
            "observed_over_expected": float(np.mean(y) / np.mean(p)),
            "slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}


def reliability(y, p, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    g = d.groupby(pd.qcut(d.p, bins, duplicates="drop"), observed=True)
    out = g.agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    out["low"], out["high"] = wilson(out.observed * out.n, out.n)
    return out


# ---------- decisions at a cut-off ----------

def wilson(hits, n, z: float = 1.96):
    """95% interval for a proportion."""
    hits, n = np.asarray(hits, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = hits / n
        centre, half = p + z**2 / (2 * n), z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
        return (centre - half) / (1 + z**2 / n), (centre + half) / (1 + z**2 / n)


def decide(y, p, cut: float) -> dict[str, float]:
    y, flag = np.asarray(y).astype(bool), np.asarray(p) >= cut
    tp, fp, fn, tn = (int(v.sum()) for v in (flag & y, flag & ~y, ~flag & y, ~flag & ~y))

    def ratio(a, b):
        return a / b if b else float("nan")

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "flagged": ratio(tp + fp, len(y)), "sensitivity": ratio(tp, tp + fn),
            "specificity": ratio(tn, tn + fp), "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn)}


def cut_for_specificity(y, p, specificity: float) -> float:
    """Lowest cut-off that keeps at least this share of negatives unflagged."""
    negatives, p = np.asarray(p)[np.asarray(y) == 0], np.unique(p)
    ok = [(negatives < c).mean() >= specificity - 1e-9 for c in p]
    return float(p[np.argmax(ok)]) if any(ok) else float(np.nextafter(p[-1], np.inf))


def net_benefit(y, p, cuts) -> np.ndarray:
    """True positives minus false positives weighted by the odds of the cut-off, per person."""
    y, p = np.asarray(y).astype(bool), np.asarray(p)
    return np.array([((p >= c) & y).mean() - ((p >= c) & ~y).mean() * c / (1 - c) for c in cuts])


# ---------- groups ----------

def subgroup_labels(rows: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "Age": pd.cut(rows.RIDAGEYR, [20, 40, 60, 70, 81], right=False, labels=["20-39", "40-59", "60-69", "70+"]).astype(str),
        "Sex": rows.RIAGENDR.map({1: "Men", 2: "Women"}),
        "Race/ethnicity": rows.RIDRETH1.map({1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
                                             4: "Non-Hispanic Black", 5: "Other, incl. Asian"}),
        "Cycle": rows.cycle,
    }


def by_subgroup(rows: pd.DataFrame, y, p, cut: float, seed: int) -> pd.DataFrame:
    y, p, out = np.asarray(y), np.asarray(p), []
    for group, labels in subgroup_labels(rows).items():
        for level in sorted(labels.unique()):
            m = (labels == level).to_numpy()
            d = decide(y[m], p[m], cut)
            sens, spec = wilson(d["tp"], d["tp"] + d["fn"]), wilson(d["tn"], d["tn"] + d["fp"])
            out.append({"group": group, "level": level, "n": int(m.sum()), "positives": int(y[m].sum()), "rate": y[m].mean(),
                        "mean_predicted": p[m].mean(), "roc_auc": roc_auc_score(y[m], p[m]),
                        "roc_auc_ci95": bootstrap_ci(y[m], p[m], seed, 500)["roc_auc"],
                        **{k: d[k] for k in ("flagged", "sensitivity", "specificity", "ppv")},
                        "sensitivity_ci95": [float(v) for v in sens], "specificity_ci95": [float(v) for v in spec]})
    return pd.DataFrame(out)


def by_severity(rows: pd.DataFrame, flag) -> pd.DataFrame:
    """Share of positives found, by how they were positive and how severe it was."""
    r = rows.assign(flag=np.asarray(flag))
    low, alb = r.low_egfr == 1, r.albuminuria == 1
    groups = {
        "Albuminuria only, UACR 30-300": ~low & (r.albuminuria_stage == "A2"),
        "Albuminuria only, UACR above 300": ~low & (r.albuminuria_stage == "A3"),
        "Low eGFR only": low & ~alb, "Low eGFR and albuminuria": low & alb,
        "eGFR 45-59": r.egfr_stage == "G3a", "eGFR 30-44": r.egfr_stage == "G3b", "eGFR below 30": r.egfr_stage.isin(["G4", "G5"]),
    }
    out = pd.DataFrame({k: {"n": int(m.sum()), "found": int(r.flag[m].sum())} for k, m in groups.items()}).T
    out["sensitivity"] = out.found / out.n
    out["low"], out["high"] = wilson(out.found, out.n)
    return out


def missed_against_found(x: pd.DataFrame, rows: pd.DataFrame, y, flag) -> pd.DataFrame:
    """Typical values for the positives we found, the positives we missed, and people without the label."""
    y, flag = np.asarray(y).astype(bool), np.asarray(flag)
    show = {"RIDAGEYR": "Age", "systolic_bp": "Systolic BP", "LBXGH": "HbA1c", "LBXSUA": "Uric acid", "LBXHGB": "Hemoglobin",
            "BMXBMI": "BMI", "diabetes": "Diabetes", "hypertension_dx": "Diagnosed hypertension", "female": "Women"}
    groups = {"Found": y & flag, "Missed": y & ~flag, "No CKD proxy": ~y}
    table = {}
    for col, name in show.items():
        table[name] = {g: pct(x[col][m].mean()) if x[col].dropna().isin([0, 1]).all() else f"{x[col][m].median():.1f}"
                       for g, m in groups.items()}
    table["eGFR"] = {g: f"{rows.egfr[m].median():.0f}" for g, m in groups.items()}
    table["UACR"] = {g: f"{rows.uacr[m].median():.0f}" for g, m in groups.items()}
    table["Albuminuria only"] = {g: pct(((rows.low_egfr == 0) & (rows.albuminuria == 1))[m].mean()) for g, m in groups.items()}
    return pd.DataFrame(table).T


# ---------- figures ----------

def style() -> None:
    plt.rcParams.update({
        "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.titlelocation": "left", "axes.titlecolor": INK, "legend.frameon": False,
        "legend.labelcolor": INK})


def save(fig, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)


def plot_curves(y, probs: dict, cut_point: dict, path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for key in ("age_sex", "logistic_a", "lightgbm_b", "lightgbm_a"):
        _, _, label, color = MODELS[key]
        fpr, tpr, _ = roc_curve(y, probs[key])
        precision, recall, _ = precision_recall_curve(y, probs[key])
        s = score_all(y, probs[key])
        a.plot(100 * fpr, 100 * tpr, color=color, lw=2, label=f"{label}: {s['roc_auc']:.3f}")
        b.plot(100 * recall[recall > 0.01], 100 * precision[recall > 0.01], color=color, lw=2, label=f"{label}: {s['pr_auc']:.3f}")
    a.plot([0, 100], [0, 100], color="#c2c2c2", lw=1, ls="--")
    b.axhline(100 * np.mean(y), color="#c2c2c2", lw=1, ls="--")
    b.text(99, 100 * np.mean(y) - 2, "Random guessing", ha="right", va="top", color=MUTED, fontsize=9)
    a.scatter(100 * (1 - cut_point["specificity"]), 100 * cut_point["sensitivity"], s=70, color=BLUE, edgecolor="white", zorder=5)
    b.scatter(100 * cut_point["sensitivity"], 100 * cut_point["ppv"], s=70, color=BLUE, edgecolor="white", zorder=5)
    a.set(xlabel="False positive rate (%)", ylabel="Sensitivity (%)", title="ROC curve (area in legend)")
    b.set(xlabel="Recall (%)", ylabel="Precision (%)", title="Precision-recall curve (area in legend)", ylim=(0, 102))
    for ax, loc in ((a, "lower right"), (b, "upper right")):
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc=loc, fontsize=9)
    fig.text(0.01, -0.02, "Dot: the chosen cut-off for LightGBM, Set A.", color=MUTED, fontsize=9)
    fig.tight_layout()
    save(fig, path)


def plot_calibration(y, p, path: Path) -> None:
    r = reliability(y, p)
    fig, (a, b) = plt.subplots(2, 1, figsize=(6, 6.4), height_ratios=[4, 1], sharex=True)
    a.plot([0, 100], [0, 100], color="#c2c2c2", lw=1, ls="--")
    a.text(97, 93, "Perfect", ha="right", va="top", color=MUTED, fontsize=9, rotation=0)
    a.errorbar(100 * r.predicted, 100 * r.observed, yerr=100 * np.array([r.observed - r.low, r.high - r.observed]).clip(0),
               color=BLUE, lw=2, marker="o", ms=7, mec="white", elinewidth=1.2)
    a.set(ylabel="Observed CKD proxy rate (%)", title="Calibration, in ten equal groups by predicted risk", xlim=(0, 100), ylim=(0, 100))
    b.hist(100 * np.asarray(p), bins=np.arange(0, 101, 2.5), color=BLUE, edgecolor="white", lw=0.8)
    b.set(xlabel="Predicted risk (%)", ylabel="Adults")
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, path)


def plot_net_benefit(y, probs: dict, path: Path) -> None:
    cuts = np.arange(0.02, 0.51, 0.01)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(100 * cuts, 100 * net_benefit(y, np.ones(len(y)), cuts), color=MUTED, lw=1.5, ls=":", label="Test everyone")
    ax.axhline(0, color="#c2c2c2", lw=1.5, label="Test no one")
    for key in ("age_sex", "logistic_a", "lightgbm_a"):
        ax.plot(100 * cuts, 100 * net_benefit(y, probs[key], cuts), color=MODELS[key][3], lw=2, label=MODELS[key][2])
    ax.set(xlabel="Risk at which a kidney test is worth doing (%)", ylabel="Net benefit (cases per 100 adults)",
           title="Decision curve: higher is better", ylim=(-1, 100 * np.mean(y) + 1), xlim=(2, 50))
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, path)


def plot_subgroups(sub: pd.DataFrame, overall: dict, path: Path) -> None:
    y, pos, last = [], 0.0, None
    for g in sub.group:
        pos += 0 if last is None else (1 if g == last else 1.7)
        y.append(pos)
        last = g
    y = np.array(y)
    fig, axes = plt.subplots(1, 3, figsize=(11, 6), sharey=True)
    for ax, (col, title) in zip(axes, [("roc_auc", "ROC-AUC"), ("sensitivity", "Sensitivity (%)"), ("specificity", "Specificity (%)")]):
        k = 1 if col == "roc_auc" else 100
        v, ci = k * sub[col], k * np.array(sub[f"{col}_ci95"].tolist())
        ax.axvline(k * overall[col], color=GREY, lw=1, ls="--")
        ax.hlines(y, ci[:, 0], ci[:, 1], color=BLUE, lw=2)
        ax.scatter(v, y, s=50, color=BLUE, edgecolor="white", zorder=3)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [f"{lv} (n={n:,})" for lv, n in zip(sub.level, sub.n)])
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[0].invert_yaxis()
    fig.suptitle("LightGBM, Set A, by subgroup at one shared cut-off", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.text(0.01, -0.02, "Lines are 95% intervals. Dashed: all test adults together.", color=MUTED, fontsize=9)
    fig.tight_layout()
    save(fig, path)


def plot_severity(sev: pd.DataFrame, overall: float, path: Path) -> None:
    sev = sev.iloc[::-1]
    y = np.arange(len(sev)) + (np.arange(len(sev)) >= 3) * 0.7
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvline(100 * overall, color=GREY, lw=1, ls="--")
    ax.hlines(y, 100 * sev.low, 100 * sev.high, color=BLUE, lw=2)
    ax.scatter(100 * sev.sensitivity, y, s=60, color=BLUE, edgecolor="white", zorder=3)
    ax.set_yticks(y, [f"{k} (n={int(n):,})" for k, n in sev.n.items()])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 100), xlabel="Share of cases found (%), with 95% interval. Dashed: all cases")
    ax.set_title("Which cases does the model find?", fontweight="bold")
    fig.tight_layout()
    save(fig, path)


# ---------- run ----------

def raw_score(key: str, x: pd.DataFrame, folder: Path) -> np.ndarray:
    saved = joblib.load(folder / f"{MODELS[key][0]}.joblib")
    if isinstance(saved, dict):
        return saved["model"].predict_proba(x[saved["columns"]])[:, 1]
    return saved.predict_proba(x[list(saved.feature_names_in_)])[:, 1]


def run(cfg: dict, split: str, reports: Path) -> None:
    style()
    figures, folder, seed = reports / "figures", ROOT / cfg["paths"]["models"], cfg["seed"]
    figures.mkdir(parents=True, exist_ok=True)
    main_key, target = cfg["evaluation"]["main_model"], cfg["evaluation"]["target_specificity"]

    probs, uncalibrated, results = {}, {}, {}
    for key, (_, feature_set, label, _) in MODELS.items():
        x_val, y_val, _ = load_split(cfg, "validation", feature_set)
        x, y, rows = load_split(cfg, split, feature_set)
        val_score = raw_score(key, x_val, folder)
        calibrate, losses = choose_calibrator(val_score, y_val, seed)
        cut = cut_for_specificity(y_val, calibrate(val_score), target)
        uncalibrated[key] = raw_score(key, x, folder)
        probs[key] = calibrate(uncalibrated[key])
        results[key] = {
            "description": label, "calibration_method": calibrate.method, "validation_log_loss": losses, "cut_off": cut,
            "scores": score_all(y, uncalibrated[key]), "ci95": bootstrap_ci(y, uncalibrated[key], seed),
            "roc_auc_by_route": roc_auc_by_route(rows, uncalibrated[key]),
            "calibration": calibration_stats(y, probs[key]), "at_cut_off": decide(y, probs[key], cut),
        }
    gains = {k: bootstrap_pr_auc_gain(y, uncalibrated[main_key], uncalibrated[k], seed) for k in ("age_sex", "logistic_a")}
    gains["lightgbm_b_over_lightgbm_a"] = bootstrap_pr_auc_gain(y, uncalibrated["lightgbm_b"], uncalibrated[main_key], seed)

    x, y, rows = load_split(cfg, split, MODELS[main_key][1])
    p, m = probs[main_key], results[main_key]
    flag, at = p >= m["cut_off"], m["at_cut_off"]
    sub, sev = by_subgroup(rows, y, p, m["cut_off"], seed), by_severity(rows, flag)
    missed = missed_against_found(x, rows, y, flag)
    cuts = {f"{100 * c:.0f}%": decide(y, p, c) for c in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)}
    cuts[f"{100 * m['cut_off']:.1f}% (chosen)"] = at
    cuts = dict(sorted(cuts.items(), key=lambda kv: -kv[1]["flagged"]))

    plot_curves(y, uncalibrated, at, figures / "eval_curves.png")
    plot_calibration(y, p, figures / "eval_calibration.png")
    plot_net_benefit(y, probs, figures / "eval_decision_curve.png")
    plot_subgroups(sub, {"roc_auc": m["scores"]["roc_auc"], **at}, figures / "eval_subgroups.png")
    plot_severity(sev, at["sensitivity"], figures / "eval_severity.png")

    final = {"scored_on": cfg["split"][split], "adults": len(y), "ckd_proxy_rate": float(y.mean()), "main_model": main_key,
             "models": results, "pr_auc_gain_of_main_model_over": gains, "subgroups": sub.to_dict("records"),
             "severity": sev.to_dict("index"), "cut_offs": cuts}
    (reports / "metrics_final.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    write_report(cfg, split, y, results, gains, sub, sev, missed, cuts, m, reports)


def write_report(cfg, split, y, results, gains, sub, sev, missed, cuts, m, reports: Path) -> None:
    at, cal = m["at_cut_off"], m["calibration"]

    def ci(v):
        return f"{v[0]:.3f} to {v[1]:.3f}"

    models = pd.DataFrame({r["description"]: {
        "PR-AUC": f"{r['scores']['pr_auc']:.3f} ({ci(r['ci95']['pr_auc'])})",
        "ROC-AUC": f"{r['scores']['roc_auc']:.3f} ({ci(r['ci95']['roc_auc'])})",
        "Recall at 90% specificity": pct(r["scores"]["recall_at_90_specificity"]),
        "Recall at 40% precision": pct(r["scores"]["recall_at_40_precision"]),
        "ROC-AUC, low eGFR": f"{r['roc_auc_by_route']['low_egfr']:.3f}",
        "ROC-AUC, albuminuria only": f"{r['roc_auc_by_route']['albuminuria_only']:.3f}",
        "Brier": f"{r['calibration']['brier']:.3f}", "Calibration": r["calibration_method"]} for r in results.values()}).T
    confusion = pd.DataFrame({"Flagged": [at["tp"], at["fp"]], "Not flagged": [at["fn"], at["tn"]]}, index=["CKD proxy", "No CKD proxy"])
    cut_table = pd.DataFrame({k: {"Flagged": pct(d["flagged"]), "Sensitivity": pct(d["sensitivity"]), "Specificity": pct(d["specificity"]),
                                  "Precision": pct(d["ppv"]), "Tests per case found": f"{1 / d['ppv']:.1f}"} for k, d in cuts.items()}).T
    sub_table = pd.DataFrame({r.level: {
        "Adults": r.n, "CKD proxy rate": pct(r.rate), "Mean predicted": pct(r.mean_predicted), "ROC-AUC": f"{r.roc_auc:.3f} ({ci(r.roc_auc_ci95)})",
        "Flagged": pct(r.flagged), "Sensitivity": pct(r.sensitivity), "Specificity": pct(r.specificity), "Precision": pct(r.ppv)}
        for r in sub.itertuples()}).T
    gaps = [f"- **{r.level}:** sensitivity {pct(r.sensitivity)} against {pct(at['sensitivity'])} overall, specificity "
            f"{pct(r.specificity)} against {pct(at['specificity'])}" for r in sub.itertuples()
            if abs(r.sensitivity - at["sensitivity"]) >= 0.10 or abs(r.specificity - at["specificity"]) >= 0.10]
    sev_table = sev.assign(n=sev.n.astype(int), found=sev.found.astype(int), sensitivity=sev.sensitivity.map(pct),
                           ci=[f"{pct(a)} to {pct(b)}" for a, b in zip(sev.low, sev.high)])[["n", "found", "sensitivity", "ci"]]
    sev_table.columns = ["Cases", "Found", "Sensitivity", "95% interval"]

    (reports / "evaluation.md").write_text("\n".join([
        "# Final evaluation\n",
        f"Written by `python src/evaluate.py`. Scored on {', '.join(cfg['split'][split])}: {len(y):,} adults, {y.mean():.1%} with the CKD "
        "proxy. That rate is also the PR-AUC of random guessing. The main model, the calibration rule and the cut-off rule were fixed "
        "before these data were used.\n",
        "The CKD proxy is a single-visit finding, not a diagnosis. These results describe a learning project, not a medical tool.\n",
        "## Models\n", "95% intervals in brackets.\n", markdown_table(models, "Model") + "\n",
        f"LightGBM on Set A gains {gains['logistic_a']['gain']:+.3f} PR-AUC over logistic regression ({gains['logistic_a']['ci95'][0]:+.3f} to "
        f"{gains['logistic_a']['ci95'][1]:+.3f}) and {gains['age_sex']['gain']:+.3f} over age and sex alone ({gains['age_sex']['ci95'][0]:+.3f} to "
        f"{gains['age_sex']['ci95'][1]:+.3f}). Adding BUN is worth a further {gains['lightgbm_b_over_lightgbm_a']['gain']:+.3f} "
        f"({gains['lightgbm_b_over_lightgbm_a']['ci95'][0]:+.3f} to {gains['lightgbm_b_over_lightgbm_a']['ci95'][1]:+.3f}).\n",
        "![ROC and precision-recall curves](figures/eval_curves.png)\n",
        "Everything below is for LightGBM on Set A.\n",
        "## At the chosen cut-off\n",
        f"The cut-off is a predicted risk of {m['cut_off']:.1%}, chosen to give {cfg['evaluation']['target_specificity']:.0%} specificity on the "
        "validation cycle.\n", markdown_table(confusion) + "\n",
        f"Sensitivity {pct(at['sensitivity'])}, specificity {pct(at['specificity'])}, precision {pct(at['ppv'])}, negative predictive value {pct(at['npv'])}.\n",
        "## Calibration\n",
        f"Observed over expected cases: {cal['observed_over_expected']:.2f} (1 is ideal, above 1 means risk is underestimated). Slope {cal['slope']:.2f} "
        f"(1 is ideal). Brier score {cal['brier']:.3f}, against {cal['brier_of_constant_rate']:.3f} for giving everyone the average risk.\n",
        "![Calibration](figures/eval_calibration.png)\n",
        "## Choosing a cut-off\n", markdown_table(cut_table, "Cut-off (predicted risk)") + "\n",
        "A blood and urine kidney test is cheap and low risk, so a screening tool can accept more false alarms than the chosen cut-off does. "
        "The decision curve shows how the model compares with testing everyone or no one.\n",
        "![Decision curve](figures/eval_decision_curve.png)\n",
        "## Subgroups\n", markdown_table(sub_table, "Group") + "\n",
        "Groups where sensitivity or specificity is at least 10 points away from the overall figure:\n", *(gaps or ["- none"]), "",
        "![Subgroups](figures/eval_subgroups.png)\n",
        "## Error analysis\n", "Share of cases found, by type and severity:\n", markdown_table(sev_table, "Case type") + "\n",
        "![Severity](figures/eval_severity.png)\n",
        "Found and missed cases compared. Medians, or percentages for yes/no items:\n", markdown_table(missed, "Measure"),
    ]) + "\n", encoding="utf-8")
    print(models.to_string(), "\n\n", confusion.to_string(), "\n\n", cut_table.to_string(), "\n\n", sub_table.to_string(), "\n\n",
          sev_table.to_string(), "\n\n", missed.to_string(), "\n\n", json.dumps(cal), "\n", json.dumps(gains), sep="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rehearse", action="store_true", help="run on the validation cycle and save to a temporary folder")
    config = load_config()
    if parser.parse_args().rehearse:
        out = Path(tempfile.gettempdir()) / "kidney_rehearsal"
        run(config, "validation", out)
        print(f"\nRehearsal only, saved to {out}")
    else:
        run(config, "test", ROOT / config["paths"]["reports"])
