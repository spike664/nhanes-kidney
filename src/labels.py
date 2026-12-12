"""Build the CKD proxy label and the study cohort.

Usage (from the project folder):
    python src/labels.py

Reads data/interim/merged.parquet. Writes data/processed/cohort.parquet,
reports/cohort_summary.md and reports/figures/ckd_proxy_by_age.png.

CKD proxy = eGFR below 60 or UACR of 30 or more at a single visit. It is not a clinical
diagnosis, which needs the finding to persist for at least three months.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import ROOT, load_config, markdown_table, pct

# Everything the label is built from or that is built from it. Never use these as features.
LABEL_COLUMNS = ["LBXSCR", "LBXSCR_RAW", "URXUMA", "URXUMA_RAW", "URXUCR", "URXUCR_RAW", "egfr", "uacr",
                 "egfr_stage", "albuminuria_stage", "low_egfr", "albuminuria", "ckd_proxy"]


def egfr_ckdepi_2021(scr, age, female):
    """CKD-EPI 2021 (race-free) eGFR in mL/min/1.73m2. scr is serum creatinine in mg/dL."""
    scr, age, female = np.asarray(scr, float), np.asarray(age, float), np.asarray(female, bool)
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = scr / kappa
    return (142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.200
            * 0.9938 ** age * np.where(female, 1.012, 1.0))


def uacr_mg_g(urine_albumin_ug_ml, urine_creatinine_mg_dl):
    """Urine albumin-to-creatinine ratio in mg/g."""
    return np.asarray(urine_albumin_ug_ml, float) / np.asarray(urine_creatinine_mg_dl, float) * 100


def add_labels(df: pd.DataFrame, egfr_threshold: float, uacr_threshold: float) -> pd.DataFrame:
    """Add eGFR, UACR, their KDIGO stages and the label. Every input must be present."""
    if df[["LBXSCR", "URXUMA", "URXUCR"]].isna().any().any():
        raise ValueError("label inputs must not be missing, apply the cohort filter first")
    egfr = egfr_ckdepi_2021(df["LBXSCR"], df["RIDAGEYR"], df["RIAGENDR"] == 2)
    uacr = uacr_mg_g(df["URXUMA"], df["URXUCR"])
    low_egfr, albuminuria = egfr < egfr_threshold, uacr >= uacr_threshold
    return df.assign(
        egfr=egfr,
        uacr=uacr,
        egfr_stage=pd.cut(egfr, [-np.inf, 15, 30, 45, 60, 90, np.inf], right=False,
                          labels=["G5", "G4", "G3b", "G3a", "G2", "G1"]).astype(str),
        albuminuria_stage=np.select([uacr < 30, uacr <= 300], ["A1", "A2"], "A3"),
        low_egfr=low_egfr.astype(int),
        albuminuria=albuminuria.astype(int),
        ckd_proxy=(low_egfr | albuminuria).astype(int),
    )


def select_cohort(df: pd.DataFrame, min_age: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cohort rules in order. Returns the cohort and a table of who was dropped."""
    rules = [
        (f"Under {min_age} years old", lambda d: d["RIDAGEYR"] >= min_age),
        ("Interview only, no exam", lambda d: d["RIDSTATR"] == 2),
        ("Pregnant", lambda d: d["RIDEXPRG"] != 1),
        ("No serum creatinine", lambda d: d["LBXSCR"].notna()),
        ("No UACR (urine albumin or creatinine missing)", lambda d: d[["URXUMA", "URXUCR"]].notna().all(axis=1)),
    ]
    flow = [{"Step": "All participants", "Dropped": 0, "Remaining": len(df)}]
    for name, keep in rules:
        kept = df[keep(df)]
        flow.append({"Step": name, "Dropped": len(df) - len(kept), "Remaining": len(kept)})
        df = kept
    return df.reset_index(drop=True), pd.DataFrame(flow).set_index("Step")


def prevalence(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for cycle, g in [*df.groupby("cycle"), ("All", df)]:
        rows[cycle] = {
            "Adults": len(g), "CKD proxy": int(g.ckd_proxy.sum()), "Rate": pct(g.ckd_proxy.mean()),
            "Low eGFR only": pct(((g.low_egfr == 1) & (g.albuminuria == 0)).mean()),
            "Albuminuria only": pct(((g.low_egfr == 0) & (g.albuminuria == 1)).mean()),
            "Both": pct(((g.low_egfr == 1) & (g.albuminuria == 1)).mean()),
            # Weights of different cycles do not cover the same number of years, so no pooled figure.
            "Weighted rate": "" if cycle == "All" else pct(np.average(g.ckd_proxy, weights=g.exam_weight)),
        }
    return pd.DataFrame(rows).T


def by_age(df: pd.DataFrame) -> pd.DataFrame:
    labels = [f"{a}-{a + 4}" for a in range(20, 80, 5)] + ["80+"]
    band = pd.cut(df["RIDAGEYR"], [*range(20, 81, 5), np.inf], right=False, labels=labels)
    return df.groupby(band, observed=True).agg(
        adults=("ckd_proxy", "size"), ckd_proxy=("ckd_proxy", "mean"),
        low_egfr=("low_egfr", "mean"), albuminuria=("albuminuria", "mean"))


def plot_by_age(table: pd.DataFrame, path) -> None:
    ink, muted = "#191919", "#666666"
    series = [("ckd_proxy", "CKD proxy (either)", "#257de0"), ("low_egfr", "eGFR below 60", "#f47230"),
              ("albuminuria", "UACR 30 or more", "#00b894")]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    x = np.arange(len(table))
    for col, label, color in series:
        y = 100 * table[col]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=label, clip_on=False, zorder=3)
        ax.annotate(f"{y.iloc[-1]:.0f}%", (x[-1], y.iloc[-1]), xytext=(9, 0), textcoords="offset points",
                    va="center", color=ink, fontsize=10)
    ax.set_xticks(x, table.index)
    ax.set_xlim(-0.3, len(table) - 0.4)
    ax.set_ylim(0, 70)
    ax.set_yticks(range(0, 71, 10), [f"{v}%" for v in range(0, 71, 10)])
    ax.set_xlabel("Age (years)", color=muted)
    ax.set_ylabel("Share of adults", color=muted)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=muted, labelsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(frameon=False, loc="upper left", labelcolor=ink, fontsize=10)
    ax.set_title("CKD proxy rate rises steeply with age", loc="left", color=ink, fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.03, f"NHANES 2005-2023, {table.adults.sum():,} adults, unweighted, single visit",
            transform=ax.transAxes, color=muted, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    paths = {k: ROOT / v for k, v in cfg["paths"].items()}
    merged = pd.read_parquet(paths["interim"] / "merged.parquet")
    cohort, flow = select_cohort(merged, cfg["cohort"]["min_age"])
    cohort = add_labels(cohort, cfg["label"]["egfr_threshold"], cfg["label"]["uacr_threshold"])
    cohort.to_parquet(paths["processed"] / "cohort.parquet", index=False)

    rates, ages = prevalence(cohort), by_age(cohort)
    plot_by_age(ages, paths["figures"] / "ckd_proxy_by_age.png")
    stages = pd.crosstab(cohort.egfr_stage, cohort.albuminuria_stage)
    stages = stages.rename_axis(index=None, columns=None)
    age_table = ages.assign(**{c: ages[c].map(pct) for c in ["ckd_proxy", "low_egfr", "albuminuria"]})
    age_table.columns = ["Adults", "CKD proxy", "eGFR < 60", "UACR >= 30"]

    (paths["reports"] / "cohort_summary.md").write_text("\n".join([
        "# Cohort and label summary\n",
        "Written by `python src/labels.py`. CKD proxy = eGFR < 60 (CKD-EPI 2021) or UACR >= 30 mg/g at a single visit. "
        "It is not a clinical diagnosis, which needs the finding to persist for at least three months.\n",
        "## Cohort flow\n", markdown_table(flow, "Step") + "\n",
        "People without UACR are dropped, not labelled from eGFR alone, because that would miss albuminuria. "
        "They have low eGFR more often than the rest, so the cohort may slightly under-represent sicker people.\n",
        "## CKD proxy by cycle\n", markdown_table(rates, "Cycle") + "\n",
        "The weighted rate uses the NHANES exam weights and estimates the US adult population for that cycle.\n",
        "## CKD proxy by age\n", markdown_table(age_table, "Age") + "\n",
        "![CKD proxy by age](figures/ckd_proxy_by_age.png)\n",
        "Ages above 80 are recorded as 80, so eGFR is slightly overestimated in the oldest group.\n",
        "## Stages (number of adults)\n", markdown_table(stages, "eGFR stage") + "\n",
        "G1 to G5 go from normal to kidney failure. A1 is UACR below 30, A2 is 30 to 300, A3 is above 300.",
    ]) + "\n", encoding="utf-8")

    for table in (flow, rates, age_table, stages):
        print(table.to_string(), "\n")


if __name__ == "__main__":
    main()
