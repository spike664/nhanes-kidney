"""What drives the main model (LightGBM, Set A)?

Usage (from the project folder):
    python src/explain.py

SHAP values on the validation cycle, so the test cycles stay out of any further analysis.
Writes reports/explainability.md and reports/figures/shap_*.png.

SHAP values are in log-odds. They describe what the model uses, not what causes kidney disease.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap

from evaluate import BLUE, GREY, INK, MUTED, choose_calibrator, cut_for_specificity, save, style
from split import load_split
from utils import ROOT, load_config, markdown_table, pct

RED = "#dc3c3d"
LOW_HIGH = LinearSegmentedColormap.from_list("low_high", [BLUE, "#b8b8b8", RED])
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
GROUPS = {
    "Age": ["RIDAGEYR"],
    "Blood pressure": ["systolic_bp", "diastolic_bp", "pulse_pressure", "hypertension_dx", "bp_meds"],
    "Diabetes and glucose": ["LBXGH", "LBXSGL", "diabetes", "insulin"],
    "Uric acid": ["LBXSUA"],
    "Blood count": ["LBXWBCSI", "LBXLYPCT", "LBXMOPCT", "LBXEOPCT", "LBXBAPCT", "LBXRBCSI", "LBXHGB", "LBXMCVSI", "LBXMC",
                    "LBXRDW", "LBXPLTSI", "LBXMPSI"],
    "Electrolytes and minerals": ["LBXSCA", "LBXSPH", "LBXSNASI", "LBXSKSI", "LBXSCLSI", "LBXSC3SI", "LBXSIR"],
    "Blood proteins": ["LBXSAL", "LBXSGB"],
    "Liver and enzymes": ["LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSGTSI", "LBXSLDSI", "LBXSTB"],
    "Body size": ["BMXBMI", "BMXHT", "waist_to_height"],
    "Cholesterol": ["LBDHDD", "non_hdl_cholesterol", "high_cholesterol_dx", "cholesterol_meds"],
    "Heart disease and stroke": ["heart_failure", "coronary_disease", "angina", "heart_attack", "stroke", "pulse"],
    "Sex": ["female"],
    "Race/ethnicity": ["race_mexican_american", "race_other_hispanic", "race_white", "race_black", "race_other"],
    "Income and education": ["INDFMPIR", "DMDEDUC2"],
    "Smoking and alcohol": ["former_smoker", "current_smoker", "drinks_per_day"],
}

NOTES = """## Does this make sense?

**Expected.** Age, blood pressure, diabetes and uric acid lead, and all push in the known direction. No single feature dominates. \
If a label input had leaked in, we would expect one to.

**Partly kidney markers.** The kidneys clear uric acid and phosphorus, so both rise when kidney function falls. They are not \
kidney tests and are not part of the label, but some of their signal is an effect of low eGFR, not an early warning of it.

**Less obvious.** Higher globulin and RDW and a lower lymphocyte share are general signs of inflammation or chronic illness. \
Low ALT is common in older and frail people. These are plausible as markers, not as causes.

**Watch.** RDW is measured differently across NHANES cycles, with no correction available, and it ranks among the top features. \
Its effect is checked in the ablations.

**Race/ethnicity** carries little weight, so the model may not need it. The ablations test this too."""


def group_importance(values: pd.DataFrame) -> pd.Series:
    """Mean size of each group's combined contribution, as a share of the total."""
    size = pd.Series({g: values[cols].sum(axis=1).abs().mean() for g, cols in GROUPS.items()})
    return (size / size.sum()).sort_values(ascending=False)


def plot_summary(x: pd.DataFrame, values: pd.DataFrame, order: list, path, seed: int) -> None:
    """One dot per person. Position is the effect on risk, colour is the feature's own value."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(8, 6.6))
    ax.axvline(0, color="#c2c2c2", lw=1)
    for i, col in enumerate(order[::-1]):
        v, f = values[col].to_numpy(), x[col].to_numpy()
        count, edges = np.histogram(v, bins=80)
        density = count[np.clip(np.digitize(v, edges) - 1, 0, 79)] / count.max()
        jitter = rng.uniform(-0.38, 0.38, len(v)) * density
        low, high = np.nanpercentile(f, [2, 98])
        shade = np.clip((f - low) / (high - low), 0, 1) if high > low else f
        known = ~np.isnan(f)
        ax.scatter(v[~known], i + jitter[~known], s=3, color="#dddddd", rasterized=True)
        dots = ax.scatter(v[known], i + jitter[known], s=3, c=shade[known], cmap=LOW_HIGH, vmin=0, vmax=1, rasterized=True)
    ax.set_yticks(range(len(order)), [NAMES[c] for c in order[::-1]])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP value: lowers risk (left), raises risk (right), in log-odds")
    ax.set_title("What drives the predictions, LightGBM Set A", fontweight="bold")
    bar = fig.colorbar(dots, ax=ax, shrink=0.5, aspect=25, ticks=[0, 1])
    bar.ax.set_yticklabels(["Low", "High"])
    bar.set_label("Value of the feature")
    bar.outline.set_visible(False)
    save(fig, path)


def plot_dependence(x: pd.DataFrame, values: pd.DataFrame, cols: list, path) -> None:
    fig, axes = plt.subplots(1, len(cols), figsize=(2.9 * len(cols), 3.4), sharey=True)
    for ax, col in zip(axes, cols):
        d = pd.DataFrame({"f": x[col], "v": values[col]}).dropna()
        low, high = d.f.quantile([0.005, 0.995])
        d = d[d.f.between(low, high)]
        ax.axhline(0, color="#c2c2c2", lw=1)
        ax.scatter(d.f, d.v, s=4, color=BLUE, alpha=0.25, lw=0, rasterized=True)
        middle = d.groupby(pd.qcut(d.f, 15, duplicates="drop"), observed=True).median()
        ax.plot(middle.f, middle.v, color=INK, lw=2)
        ax.set_title(NAMES[col], fontsize=10)
    axes[0].set_ylabel("SHAP value (log-odds)")
    fig.suptitle("Effect of the five strongest numeric features (line: median)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, path)


def show_value(col: str, v: float) -> str:
    if np.isnan(v):
        return "missing"
    if set(GROUPS["Race/ethnicity"] + ["female", "diabetes", "insulin", "hypertension_dx", "bp_meds", "former_smoker",
            "current_smoker", "high_cholesterol_dx", "cholesterol_meds", *GROUPS["Heart disease and stroke"][:-1]]) & {col}:
        return "yes" if v else "no"
    return f"{v:.2f}" if abs(v) < 2 else f"{v:.1f}".removesuffix(".0")


def plot_people(x, values, people: dict, risk, path) -> None:
    fig, axes = plt.subplots(1, len(people), figsize=(4.6 * len(people), 4.2))
    for ax, (title, i) in zip(axes, people.items()):
        top = values.iloc[i].sort_values(key=abs, ascending=False)[:8][::-1]
        ax.barh(range(8), top, color=[RED if v > 0 else BLUE for v in top], height=0.62)
        ax.axvline(0, color="#c2c2c2", lw=1)
        ax.set_yticks(range(8), [f"{NAMES[c]}: {show_value(c, x[c].iloc[i])}" for c in top.index])
        ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{title}\nPredicted risk {risk[i]:.0%}", fontsize=10.5)
        ax.set_xlabel("SHAP value (log-odds)")
    fig.suptitle("Three people from the validation cycle: red raises the risk, blue lowers it", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, path)


def pick_people(rows: pd.DataFrame, risk: np.ndarray, cut: float) -> dict[str, int]:
    """The most typical person of each kind: the one at the median risk of their group."""
    y, flag = rows.ckd_proxy.to_numpy() == 1, risk >= cut
    out = {}
    for title, mask in {"Correctly flagged": y & flag, "Missed case": y & ~flag, "False alarm": ~y & flag}.items():
        i = np.flatnonzero(mask)
        out[title] = int(i[np.argmin(np.abs(risk[i] - np.median(risk[i])))])
    return out


def main() -> None:
    cfg = load_config()
    style()
    reports, figures = ROOT / cfg["paths"]["reports"], ROOT / cfg["paths"]["figures"]
    saved = joblib.load(ROOT / cfg["paths"]["models"] / "gbm_set_a.joblib")
    model, columns = saved["model"], saved["columns"]
    x, y, rows = load_split(cfg, "validation", "A")
    x = x[columns]
    assert sorted(sum(GROUPS.values(), [])) == sorted(columns) == sorted(NAMES)

    explainer = shap.TreeExplainer(model)
    raw = explainer(x)
    values = pd.DataFrame(raw.values, columns=columns)
    margin = model.predict_proba(x, raw_score=True)
    margin = margin if margin.ndim == 1 else margin[:, 1]
    assert np.allclose(values.sum(axis=1) + raw.base_values, margin, atol=1e-4), "SHAP values must add up to the prediction"

    importance = values.abs().mean().sort_values(ascending=False)
    share = importance / importance.sum()
    groups = group_importance(values)
    score = model.predict_proba(x)[:, 1]
    calibrate, _ = choose_calibrator(score, y, cfg["seed"])
    risk = calibrate(score)
    people = pick_people(rows, risk, cut_for_specificity(y, risk, cfg["evaluation"]["target_specificity"]))

    plot_summary(x, values, list(importance.index[:15]), figures / "shap_summary.png", cfg["seed"])
    numeric = [c for c in importance.index if x[c].nunique() > 10][:5]
    plot_dependence(x, values, numeric, figures / "shap_dependence.png")
    plot_people(x, values, people, risk, figures / "shap_individuals.png")

    top = pd.DataFrame({"Share of importance": share[:15].map(pct),
                        "Direction": [f"{x[c].corr(values[c], method='spearman'):+.2f}" for c in share.index[:15]]},
                       index=share.index[:15]).rename(index=NAMES)
    facts = pd.DataFrame({t: {"Predicted risk": f"{risk[i]:.0%}", "eGFR": f"{rows.egfr[i]:.0f}", "UACR": f"{rows.uacr[i]:.0f}",
                              "CKD proxy": "yes" if y[i] else "no"} for t, i in people.items()}).T

    (reports / "explainability.md").write_text("\n".join([
        "# What drives the model\n",
        f"Written by `python src/explain.py`. SHAP values for LightGBM on Set A, over the {len(x):,} adults of the validation cycle. "
        "They show what the model relies on. They do not show what causes kidney disease.\n",
        "## Strongest features\n",
        "Direction is the rank correlation between a feature and its effect: near +1, higher values raise the predicted risk.\n",
        markdown_table(top, "Feature") + "\n",
        "![SHAP summary](figures/shap_summary.png)\n",
        "## By topic\n",
        "Related features share credit between them, so the topic totals are easier to interpret than single features.\n",
        markdown_table(pd.DataFrame({"Share of importance": groups.map(pct)}), "Topic") + "\n",
        "## How the risk changes\n", "![SHAP dependence](figures/shap_dependence.png)\n",
        "## Three individual predictions\n",
        "Each is the person at the median predicted risk of their group. The model never sees eGFR or UACR.\n",
        markdown_table(facts, "Person") + "\n", "![Individual explanations](figures/shap_individuals.png)\n",
        NOTES,
    ]) + "\n", encoding="utf-8")
    print(top.to_string(), "\n\n", groups.map(pct).to_string(), "\n\n", facts.to_string(), sep="")


if __name__ == "__main__":
    main()
