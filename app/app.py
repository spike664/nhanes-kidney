"""Demo: estimate the chance of a CKD proxy finding from routine health data.

Usage (from the project folder):
    python src/risk_score.py          # once, to build the app model
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from explain import NAMES  # noqa: E402
from risk_score import build_row  # noqa: E402

MODEL_PATH = ROOT / "models" / "app_model.joblib"
YES_NO = {
    "Conditions": {
        "diabetes_dx": "Diabetes", "hypertension_dx": "High blood pressure", "high_cholesterol_dx": "High cholesterol",
        "heart_failure": "Heart failure", "coronary_disease": "Coronary heart disease", "angina": "Angina",
        "heart_attack": "Heart attack", "stroke": "Stroke"},
    "Medication": {"insulin": "Insulin", "bp_meds": "Blood pressure medication", "cholesterol_meds": "Cholesterol medication"},
}
# column: (label, lowest, highest, step)
COMMON = {
    "LBXGH": ("HbA1c (%)", 3.0, 18.0, 0.1), "LBXSGL": ("Glucose (mg/dL)", 30.0, 900.0, 1.0),
    "LBXTC": ("Total cholesterol (mg/dL)", 50.0, 800.0, 1.0), "LBDHDD": ("HDL cholesterol (mg/dL)", 5.0, 220.0, 1.0),
    "LBXHGB": ("Hemoglobin (g/dL)", 5.0, 21.0, 0.1), "LBXSUA": ("Uric acid (mg/dL)", 0.5, 18.0, 0.1),
    "LBXSAL": ("Albumin, blood (g/dL)", 1.0, 6.0, 0.1), "LBXSATSI": ("ALT (U/L)", 1.0, 1500.0, 1.0),
    "LBXSASSI": ("AST (U/L)", 1.0, 1500.0, 1.0),
}
MORE = {
    "LBXSTP": ("Total protein (g/dL)", 3.0, 12.0, 0.1), "LBXSAPSI": ("Alkaline phosphatase (U/L)", 5.0, 1000.0, 1.0),
    "LBXSGTSI": ("GGT (U/L)", 2.0, 2500.0, 1.0), "LBXSLDSI": ("LDH (U/L)", 4.0, 1600.0, 1.0),
    "LBXSTB": ("Bilirubin (mg/dL)", 0.0, 15.0, 0.1), "LBXSCA": ("Calcium (mg/dL)", 6.0, 15.0, 0.1),
    "LBXSPH": ("Phosphorus (mg/dL)", 1.0, 11.0, 0.1), "LBXSNASI": ("Sodium (mmol/L)", 95.0, 170.0, 1.0),
    "LBXSKSI": ("Potassium (mmol/L)", 2.0, 8.0, 0.1), "LBXSCLSI": ("Chloride (mmol/L)", 70.0, 135.0, 1.0),
    "LBXSC3SI": ("Bicarbonate (mmol/L)", 10.0, 45.0, 1.0), "LBXSIR": ("Iron (ug/dL)", 2.0, 560.0, 1.0),
    "LBXWBCSI": ("White cells (1000/uL)", 1.0, 100.0, 0.1), "LBXLYPCT": ("Lymphocytes (%)", 2.0, 95.0, 0.1),
    "LBXRBCSI": ("Red cells (million/uL)", 1.5, 8.5, 0.01), "LBXMCVSI": ("MCV (fL)", 35.0, 130.0, 0.1),
    "LBXMC": ("MCHC (g/dL)", 25.0, 40.0, 0.1), "LBXRDW": ("RDW (%)", 9.0, 38.0, 0.1),
    "LBXPLTSI": ("Platelets (1000/uL)", 4.0, 1000.0, 1.0),
}
# Features that are worked out from several answers. Each needs all of its inputs.
DERIVED = {
    "BMXBMI": ["BMXWT", "BMXHT"], "waist_to_height": ["BMXWAIST", "BMXHT"], "pulse_pressure": ["systolic_bp", "diastolic_bp"],
    "non_hdl_cholesterol": ["LBXTC", "LBDHDD"], "LBXSGB": ["LBXSTP", "LBXSAL"], "diabetes": ["diabetes_dx"],
    "female": ["RIAGENDR"], "former_smoker": ["smoking"], "current_smoker": ["smoking"],
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def lab_inputs(fields: dict) -> dict:
    columns, out = st.columns(3), {}
    for i, (key, (label, low, high, step)) in enumerate(fields.items()):
        digits = {1.0: "%.0f", 0.1: "%.1f", 0.01: "%.2f"}[step]
        out[key] = columns[i % 3].number_input(label, low, high, value=None, step=step, format=digits, placeholder="Leave blank", key=key)
    return out


def ask() -> dict | None:
    """The form. Returns cohort-style answers once it has been submitted."""
    with st.form("person"):
        st.subheader("About you")
        a, b, c = st.columns(3)
        age = a.number_input("Age (80 means 80 or older)", 20, 80, 50, key="age")
        sex = b.radio("Sex", ["Female", "Male"], horizontal=True, key="sex")
        smoking = c.selectbox("Smoking", ["Never", "Former", "Current"], key="smoking")
        height = a.number_input("Height (cm)", 120.0, 210.0, 168.0, 0.5, format="%.1f", key="height")
        weight = b.number_input("Weight (kg)", 30.0, 260.0, 78.0, 0.5, format="%.1f", key="weight")
        waist = c.number_input("Waist (cm)", 50.0, 190.0, 96.0, 0.5, format="%.1f", key="waist")
        systolic = a.number_input("Systolic blood pressure (upper)", 60, 260, 122, key="systolic")
        diastolic = b.number_input("Diastolic blood pressure (lower)", 20, 160, 72, key="diastolic")

        answers = {}
        left, right = st.columns([2, 1])
        for box, (title, fields) in zip((left, right), YES_NO.items()):
            box.markdown(f"**{title}**")
            slots = box.columns(2) if len(fields) > 4 else [box]
            for i, (key, label) in enumerate(fields.items()):
                answers[key] = float(slots[i % len(slots)].checkbox(label, key=key))

        st.subheader("Blood test results")
        st.caption("Optional. Leave anything you do not know blank. More results give a better estimate.")
        answers |= lab_inputs(COMMON)
        with st.expander("More blood test results"):
            answers |= lab_inputs(MORE)
        if not st.form_submit_button("Estimate risk", type="primary"):
            return None
    if diastolic >= systolic:
        st.error("The lower blood pressure value must be smaller than the upper one.")
        return None
    return answers | {
        "RIDAGEYR": float(age), "RIAGENDR": 2 if sex == "Female" else 1, "BMXHT": height, "BMXWT": weight, "BMXWAIST": waist,
        "systolic_bp": float(systolic), "diastolic_bp": float(diastolic),
        "smoking": {"Never": 0.0, "Former": 1.0, "Current": 2.0}[smoking]}


def explanation(model, answers: dict, n: int = 8) -> pd.DataFrame:
    """The strongest answers, plus one bar for everything that was left blank."""
    known = {k for k, v in answers.items() if v is not None}
    row = build_row(answers, model.limits)
    values = model.contributions(row)
    given = [c for c in values.index if set(DERIVED.get(c, [c])) <= known]
    top = values[given].sort_values(key=abs, ascending=False).head(n)

    def label(c: str) -> str:
        v = row[c].iloc[0]
        if c == "female":
            return "Sex: female" if v else "Sex: male"
        if c in DERIVED and c.endswith("smoker") or c == "diabetes" or any(c in f for f in YES_NO.values()):
            return f"{NAMES[c]}: {'yes' if v else 'no'}"
        return f"{NAMES[c]}: {v:.2f}" if abs(v) < 2 else f"{NAMES[c]}: {v:.1f}".removesuffix(".0")

    table = pd.DataFrame({"Answer": [label(c) for c in top.index], "Effect": top.to_numpy()})
    rest = values.drop(top.index).sum()
    table.loc[len(table)] = ["Everything else, including blanks", rest]
    table["Direction"] = ["Raises the estimate" if v > 0 else "Lowers the estimate" for v in table["Effect"]]
    return table


def chart(table: pd.DataFrame) -> alt.Chart:
    return alt.Chart(table).mark_bar(size=18, cornerRadiusEnd=4).encode(
        x=alt.X("Effect:Q", title="Effect on the estimate (log-odds)"),
        y=alt.Y("Answer:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises the estimate", "Lowers the estimate"],
                                                        range=["#dc3c3d", "#257de0"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Answer", alt.Tooltip("Effect:Q", format="+.2f")],
    ).properties(height=34 * len(table) + 40)


def show_result(model, answers: dict) -> None:
    risk, age = model.risk(answers), answers["RIDAGEYR"]
    group, usual = model.usual_rate(age, answers["RIAGENDR"] == 2)
    st.subheader("Estimate")
    a, b = st.columns(2)
    a.metric("Estimated chance of a CKD proxy finding", f"{risk:.0%}")
    b.metric(f"Share of survey adults with the finding, same sex, age {group}", f"{usual:.0%}")
    if risk >= model.cut_off:
        st.warning(f"This is above the model's {model.cut_off:.0%} cut-off. When the model was tested with complete blood results, about half of the people above it had the finding.")
    else:
        st.info(f"This is below the model's {model.cut_off:.0%} cut-off. **That does not rule out kidney disease.** "
                "When the model was tested with complete blood results, 45% of the people who had the finding were below it.")
    if age < 40:
        st.info("The model works poorly under 40: in testing it caught only 9% of cases aged 20 to 39.")
    blank = sum(answers[k] is None for k in COMMON)
    if blank:
        st.caption(f"{blank} of the {len(COMMON)} common blood tests were left blank, so this estimate is less precise.")
    st.markdown("The only way to know is a kidney check: a blood test for creatinine and a urine test for albumin. "
                "If you are concerned, talk to a doctor.")

    st.subheader("What shaped this estimate")
    st.altair_chart(chart(explanation(model, answers)), width="stretch")
    st.caption("These are patterns the model learned from survey data. They are not causes, and changing one of them would not "
               "necessarily change your health.")


def main() -> None:
    st.set_page_config(page_title="CKD proxy screening demo", page_icon=":material/monitor_heart:")
    st.title("Who might need a kidney test?")
    st.error("**Not medical advice.** This is a learning project, not a diagnostic tool. It has not been clinically validated. "
             "Do not use it to make health decisions.")
    st.markdown("This demo estimates the chance of a **CKD proxy** finding (reduced kidney filtration, or albumin in the urine, at a "
                "single visit) from routine health data, without using a kidney test. It learned from US survey data (NHANES, 2005-2014).")
    if not MODEL_PATH.exists():
        st.warning("The app model has not been built yet. Run `python src/risk_score.py` first.")
        st.stop()
    answers = ask()
    if answers:
        show_result(load_model(), answers)
    with st.expander("About this model"):
        st.markdown(
            "- Adults 20 and over. Not for use in pregnancy, or for people who already know they have kidney disease.\n"
            "- On later survey cycles (2017-2023) the full model, with complete blood results, reached a ROC-AUC of 0.83 and found 55% of cases at its cut-off. "
            "It found 39% of people whose only finding was mildly raised urine albumin.\n"
            "- It found fewer cases in women than in men, and fewer in Mexican American adults than in other groups.\n"
            "- Blank fields are filled with typical values for your age group and sex, and the estimate is adjusted for that. "
            "With few blood tests the estimate is less precise than the figures above.\n"
            "- Race/ethnicity is not asked for. The estimate is averaged over the groups in the training data.\n"
            "- Nothing you enter is saved.")


main()
