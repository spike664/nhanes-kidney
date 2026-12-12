"""Merge the raw files into one table with one row per participant.

Usage (from the project folder):
    python src/build_dataset.py

Writes data/interim/merged.parquet and reports/missingness.csv.
Everyone is kept here. The cohort filter and the label come in the next step.

Lab columns keep their NHANES names and hold corrected values (see calibration.py).
The three label inputs also keep the uncorrected value in a *_RAW column.
"""
import numpy as np
import pandas as pd

from calibration import (correct_feature, correct_serum_creatinine, correct_triglycerides,
                         correct_urine_albumin, correct_urine_creatinine)
from utils import ROOT, clean_missing_codes, load_config, read_raw

DEMO = ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "RIDEXPRG", "RIDSTATR", "DMDEDUC2", "INDFMPIR",
        "SDMVPSU", "SDMVSTRA"]
BIOPRO_FEATURES = ["LBXSBU", "LBXSUA", "LBXSGL", "LBXSAL", "LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSGTSI",
                   "LBXSLDSI", "LBXSTB", "LBXSTP", "LBXSCA", "LBXSPH", "LBXSNASI", "LBXSKSI", "LBXSCLSI",
                   "LBXSC3SI", "LBXSIR"]
CBC = ["LBXWBCSI", "LBXLYPCT", "LBXMOPCT", "LBXNEPCT", "LBXEOPCT", "LBXBAPCT", "LBXRBCSI", "LBXHGB", "LBXHCT",
       "LBXMCVSI", "LBXMCHSI", "LBXMC", "LBXRDW", "LBXPLTSI", "LBXMPSI"]
BODY = ["BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"]
HEART = {"MCQ160B": "heart_failure", "MCQ160C": "coronary_disease", "MCQ160D": "angina",
         "MCQ160E": "heart_attack", "MCQ160F": "stroke"}
MAX_AGE = 80  # 2005-2006 goes up to 85, every later cycle stops at 80


def yes_no(s: pd.Series) -> pd.Series:
    """NHANES 1 = yes, 2 = no, to 1 and 0. Anything else becomes missing."""
    return s.map({1: 1.0, 2: 0.0})


def column(df: pd.DataFrame, *names: str) -> pd.Series:
    """The first of `names` that exists, or an all-missing column."""
    for name in names:
        if name in df:
            return df[name]
    return pd.Series(np.nan, index=df.index)


def demographics(df: pd.DataFrame) -> pd.DataFrame:
    out = df[DEMO].copy()
    out["RIDAGEYR"] = out["RIDAGEYR"].clip(upper=MAX_AGE)
    out["exam_weight"] = column(df, "WTMEC2YR", "WTMECPRP")
    return out


def biochemistry(df: pd.DataFrame, cycle: str) -> pd.DataFrame:
    out = df[["SEQN"]].copy()
    out["LBXSCR_RAW"] = df["LBXSCR"]
    out["LBXSCR"] = correct_serum_creatinine(df["LBXSCR"], cycle)
    for col in BIOPRO_FEATURES:
        out[col] = correct_feature(df[col], col, cycle)
    # Globulin is total protein minus albumin, so it is rebuilt from the corrected albumin.
    # Osmolality (LBXSOSSI) is calculated from BUN and is not carried forward at all.
    out["LBXSGB"] = out["LBXSTP"] - out["LBXSAL"]
    return out


def urine(df: pd.DataFrame, cycle: str) -> pd.DataFrame:
    return pd.DataFrame({
        "SEQN": df["SEQN"],
        "URXUMA_RAW": df["URXUMA"], "URXUCR_RAW": df["URXUCR"],
        "URXUMA": correct_urine_albumin(df["URXUMA"], cycle),
        "URXUCR": correct_urine_creatinine(df["URXUCR"], cycle),
    })


def blood_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Average all readings. A diastolic reading of 0 is not a pressure and is ignored."""
    device = "BPXO" if "BPXOSY1" in df else "BPX"
    sys_cols = [c for c in df if c.startswith(f"{device}SY")]
    dia_cols = [c for c in df if c.startswith(f"{device}DI")]
    pulse_cols = [c for c in df if c.startswith("BPXOPLS")] or ["BPXPLS"]
    return pd.DataFrame({
        "SEQN": df["SEQN"],
        "systolic_bp": df[sys_cols].mean(axis=1),
        "diastolic_bp": df[dia_cols].replace(0, np.nan).mean(axis=1),
        "pulse": df[pulse_cols].replace(0, np.nan).mean(axis=1),
    })


def diabetes(df: pd.DataFrame) -> pd.DataFrame:
    """Borderline (3) counts as not diagnosed. Insulin was asked only of people with diabetes from 2017."""
    diagnosed = df["DIQ010"].map({1: 1.0, 2: 0.0, 3: 0.0})
    insulin = yes_no(df["DIQ050"]).mask(diagnosed == 0, 0.0)
    return pd.DataFrame({"SEQN": df["SEQN"], "diabetes_dx": diagnosed, "insulin": insulin})


def bp_cholesterol(df: pd.DataFrame) -> pd.DataFrame:
    """Follow-up questions were skipped after a "no", so a skipped follow-up is also a "no"."""
    high_bp = yes_no(df["BPQ020"])
    bp_meds = yes_no(column(df, "BPQ050A", "BPQ150"))
    bp_meds = bp_meds.mask(bp_meds.isna() & ((high_bp == 0) | (column(df, "BPQ040A") == 2)), 0.0)

    never_checked = column(df, "BPQ060") == 2
    high_chol = yes_no(df["BPQ080"])
    high_chol = high_chol.mask(high_chol.isna() & never_checked, 0.0)
    chol_meds = yes_no(column(df, "BPQ100D", "BPQ101D"))
    not_told = column(df, "BPQ090D") == 2
    skipped = column(df, "BPQ090D").isna() & (high_chol == 0) & ("BPQ101D" not in df)
    chol_meds = chol_meds.mask(chol_meds.isna() & (not_told | skipped), 0.0)
    return pd.DataFrame({"SEQN": df["SEQN"], "hypertension_dx": high_bp, "bp_meds": bp_meds,
                         "high_cholesterol_dx": high_chol, "cholesterol_meds": chol_meds})


def smoking(df: pd.DataFrame) -> pd.DataFrame:
    """0 = never, 1 = former, 2 = current."""
    now = df["SMQ040"].map({1: 2.0, 2: 2.0, 3: 1.0})
    return pd.DataFrame({"SEQN": df["SEQN"], "smoking": now.mask(df["SMQ020"] == 2, 0.0)})


def alcohol(df: pd.DataFrame) -> pd.DataFrame:
    """Drinks per drinking day over the last 12 months, 0 for people who did not drink.

    ALQ101 ("12 drinks in a year") and ALQ111 ("ever had a drink") are different questions,
    so only the number of drinks is comparable across cycles.
    """
    none = (column(df, "ALQ120Q", "ALQ121") == 0) | (column(df, "ALQ110", "ALQ111") == 2)
    return pd.DataFrame({"SEQN": df["SEQN"], "drinks_per_day": df["ALQ130"].mask(none, 0.0)})


def build_cycle(cfg: dict, c: dict) -> pd.DataFrame:
    cycle = c["cycle"]

    def load(base: str) -> pd.DataFrame:
        return clean_missing_codes(read_raw(cfg, c, base), cfg["missing_codes"])[0]

    trig = load("TRIGLY")
    trig = pd.DataFrame({"SEQN": trig["SEQN"], "LBDLDL": trig["LBDLDL"],
                         "LBXTR": correct_triglycerides(column(trig, "LBXTR", "LBXTLG"), cycle)})
    mcq = load("MCQ")
    heart = mcq[["SEQN"]].assign(**{name: yes_no(mcq[code]) for code, name in HEART.items()})

    df = demographics(load("DEMO"))
    n = len(df)
    parts = [load("BMX")[["SEQN", *BODY]], blood_pressure(load("BP")), biochemistry(load("BIOPRO"), cycle),
             urine(load("ALB_CR"), cycle), load("GHB")[["SEQN", "LBXGH"]], load("CBC")[["SEQN", *CBC]],
             load("TCHOL")[["SEQN", "LBXTC"]], load("HDL")[["SEQN", "LBDHDD"]], trig, diabetes(load("DIQ")),
             bp_cholesterol(load("BPQ")), heart, smoking(load("SMQ")), alcohol(load("ALQ"))]
    for part in parts:
        df = df.merge(part, on="SEQN", how="left", validate="1:1")
        assert len(df) == n, f"{cycle}: a join changed the row count"
    df.insert(1, "cycle", cycle)
    return df


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Percent missing per column: everyone, examined adults, then examined adults by cycle."""
    adults = df[(df.RIDAGEYR >= 20) & (df.RIDSTATR == 2)]
    out = pd.DataFrame({"all_participants": df.isna().mean(), "examined_adults": adults.isna().mean()})
    by_cycle = adults.drop(columns="cycle").isna().groupby(adults["cycle"]).mean().T
    return (out.join(by_cycle) * 100).round(1).rename_axis("column")


def main() -> None:
    cfg = load_config()
    df = pd.concat([build_cycle(cfg, c) for c in cfg["cycles"]], ignore_index=True)
    assert df["SEQN"].is_unique

    path = ROOT / cfg["paths"]["interim"] / "merged.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    miss = missingness(df)
    miss.to_csv(ROOT / cfg["paths"]["reports"] / "missingness.csv")

    rows = df.groupby("cycle").agg(rows=("SEQN", "size"), unique_seqn=("SEQN", "nunique"))
    rows["adults_20_plus"] = df[df.RIDAGEYR >= 20].groupby("cycle").size()
    rows["with_creatinine"] = df[(df.RIDAGEYR >= 20) & df.LBXSCR.notna()].groupby("cycle").size()
    rows.loc["Total"] = rows.sum()
    print(rows.to_string())
    print(f"\nTable: {df.shape[0]:,} rows x {df.shape[1]} columns, saved to {path.relative_to(ROOT).as_posix()}")
    print("\nMost missing columns, examined adults (%):")
    print(miss["examined_adults"].sort_values(ascending=False).head(12).to_string())


if __name__ == "__main__":
    main()
