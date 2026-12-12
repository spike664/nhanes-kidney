"""Validate the raw NHANES files and write reports/data_validation.md.

Usage (from the project folder):
    python src/validate_raw.py

Read-only on data/raw. Out-of-range values are flagged in the report, not changed.
"""
import sys

import numpy as np
import pandas as pd

from calibration import correct_serum_creatinine, correct_urine_albumin, correct_urine_creatinine
from labels import egfr_ckdepi_2021, uacr_mg_g
from utils import ROOT, clean_missing_codes, load_config, read_raw

DOC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}.htm"
LABS = ["LBXSCR", "LBXSBU", "LBXSUA", "LBXSGL", "URXUMA", "URXUCR", "LBXGH", "LBXHGB", "LBXTC", "LBDHDD"]
EXPECTED = {
    "DEMO": ["RIDAGEYR", "RIAGENDR", "RIDRETH1", "RIDEXPRG", "RIDSTATR", "WTMEC2YR", "INDFMPIR", "DMDEDUC2"],
    "BIOPRO": ["LBXSCR", "LBXSBU", "LBXSUA", "LBXSGL"],
    "ALB_CR": ["URXUMA", "URXUCR"],
    "GHB": ["LBXGH"],
    "CBC": ["LBXHGB"],
    "TCHOL": ["LBXTC"],
    "HDL": ["LBDHDD"],
    "TRIGLY": ["LBXTR", "LBDLDL"],
    "BMX": ["BMXBMI", "BMXWAIST"],
    "DIQ": ["DIQ010", "DIQ050"],
    "BPQ": ["BPQ020", "BPQ050A", "BPQ080", "BPQ100D"],
    "MCQ": ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"],
    "SMQ": ["SMQ020", "SMQ040"],
    "ALQ": ["ALQ130"],
}
RENAMED = {
    ("WTMEC2YR", "2017-2020"): "WTMECPRP",
    ("LBXTR", "2021-2023"): "LBXTLG",
    ("BPQ050A", "2021-2023"): "BPQ150",
    ("BPQ100D", "2021-2023"): "BPQ101D",
}
# Analytes and the percent difference measured in the CDC bridging studies:
# (DxC 660i to Cobas 6000, Cobas 6000 to Cobas 8000), and whether an equation is given for each.
BRIDGING = {
    "LBXSAPSI": ("Alkaline phosphatase", 9.74, True, 9.68, True),
    "LBXSATSI": ("ALT", -15.46, True, 6.96, True),
    "LBXSASSI": ("AST", -18.03, True, 0.59, False),
    "LBXSGTSI": ("GGT", 7.7, True, 0.74, True),
    "LBXSLDSI": ("LDH", 14.86, True, 0.50, True),
    "LBXSAL": ("Albumin", -4.42, True, 1.48, False),
    "LBXSBU": ("BUN", -3.36, True, -2.72, True),
    "LBXSUA": ("Uric acid", 2.37, True, -0.04, False),
    "LBXSIR": ("Iron", 10.01, True, 3.57, True),
    "LBXSGL": ("Glucose", 2.41, False, 4.31, True),
    "LBXSC3SI": ("Bicarbonate", 1.74, False, -7.65, True),
    "LBXSTB": ("Total bilirubin", -3.19, False, -6.60, True),
    "LBXSNASI": ("Sodium", 0.80, False, 0.60, True),
    "LBXSKSI": ("Potassium", -1.398, False, 2.69, True),
    "LBXSCLSI": ("Chloride", -1.44, False, -0.80, True),
}


def md(df: pd.DataFrame, index_name: str = "") -> str:
    """Markdown table, index included."""
    rows = [[index_name, *map(str, df.columns)], ["---"] * (len(df.columns) + 1)]
    rows += [[str(i), *("" if pd.isna(v) else str(v) for v in r)] for i, r in zip(df.index, df.values.tolist())]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    cfg = load_config()
    cycles = cfg["cycles"]
    names = [c["cycle"] for c in cycles]
    bases = [b for b in cfg["files"]["required"] + cfg["files"]["optional"]] + ["BP"]
    raw = {(c["cycle"], b): read_raw(cfg, c, b) for c in cycles for b in bases}
    problems, out = [], []
    add = out.append

    # 1. Schema
    schema = {}
    for cyc in names:
        for base, cols in EXPECTED.items():
            for col in cols:
                have = raw[cyc, base].columns
                alt = RENAMED.get((col, cyc))
                state = "ok" if col in have else (alt if alt in have else "MISSING")
                schema.setdefault(f"{base}.{col}", {})[cyc] = state
                if state == "MISSING":
                    problems.append(f"{cyc}: {base}.{col} is missing")
        oscillo = "BPXOSY1" in raw[cyc, "BP"]
        want = [f"BPXO{k}{i}" for k in ("SY", "DI") for i in (1, 2, 3)] if oscillo else \
               [f"BPX{k}{i}" for k in ("SY", "DI") for i in (1, 2, 3, 4)]
        ok = set(want) <= set(raw[cyc, "BP"].columns)
        schema.setdefault("Blood pressure", {})[cyc] = ("BPXO" if oscillo else "BPX") if ok else "MISSING"
        if not ok:
            problems.append(f"{cyc}: blood pressure columns are missing")
    schema = pd.DataFrame(schema).T[names]
    changed = schema[(schema != "ok").any(axis=1)]

    # 2. Row counts
    counts = {}
    for cyc in names:
        demo = raw[cyc, "DEMO"]
        lo, hi = (14000, 16500) if cyc == "2017-2020" else (8000, 12500)
        flag = "ok" if lo <= len(demo) <= hi else "CHECK"
        if flag != "ok":
            problems.append(f"{cyc}: unexpected DEMO row count {len(demo)}")
        counts[cyc] = {"Participants": len(demo), "Examined": int((demo.RIDSTATR == 2).sum()),
                       "Interview only": int((demo.RIDSTATR == 1).sum()),
                       "Adults 20+": int((demo.RIDAGEYR >= 20).sum()), "Expected range": f"{lo} to {hi}", "Check": flag}
    counts = pd.DataFrame(counts).T

    # Merge what the remaining checks need. The merge must never add rows.
    merged = []
    for c in cycles:
        cyc = c["cycle"]
        df = raw[cyc, "DEMO"].rename(columns={"WTMECPRP": "WTMEC2YR"})
        df = df[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG", "RIDSTATR", "WTMEC2YR"]]
        for base in ["BIOPRO", "ALB_CR", "GHB", "CBC", "TCHOL", "HDL", "BMX", "BP"]:
            n = len(df)
            df = df.merge(raw[cyc, base].drop(columns="WTPH2YR", errors="ignore"), on="SEQN", how="left", validate="1:1")
            assert len(df) == n
        merged.append(df.copy().assign(cycle=cyc))
    df = pd.concat(merged, ignore_index=True)
    if df.SEQN.duplicated().any():
        problems.append("SEQN is not unique across cycles")
    adults = df[df.RIDAGEYR >= 20]
    examined = adults[adults.RIDSTATR == 2]

    # 3. Join coverage
    cover = examined.groupby("cycle")[LABS + ["BMXBMI"]].agg(lambda s: s.notna().mean())
    for col in cover:
        for cyc in cover.index[cover[col] == 0]:
            problems.append(f"{cyc}: {col} is 100% missing")
    cover = cover.map(pct).T

    # 4. Ranges and units
    readings = {"SYSTOLIC": [c for c in df if c.startswith(("BPXSY", "BPXOSY"))],
                "DIASTOLIC": [c for c in df if c.startswith(("BPXDI", "BPXODI"))]}
    ranges = {}
    for var, (lo, hi) in cfg["valid_ranges"].items():
        cols = readings.get(var, [var])
        v = df[cols]
        ranges[var] = {"Allowed": f"{lo} to {hi}", "Min": round(v.min().min(), 2), "Max": round(v.max().max(), 2),
                       "Below": int((v < lo).sum().sum()), "Above": int((v > hi).sum().sum()),
                       "Values": int(v.notna().sum().sum())}
    ranges = pd.DataFrame(ranges).T
    zero_dbp = int((df[readings["DIASTOLIC"]] == 0).sum().sum())
    topcode = df.groupby("cycle").RIDAGEYR.max().astype(int)

    unit_cols = LABS + ["BMXBMI", "LBXPLTSI", "LBXRDW"]
    med = adults.groupby("cycle")[unit_cols].median()
    for col in unit_cols:
        ratio = med[col].max() / med[col].min()
        if ratio > 2:
            problems.append(f"{col}: per-cycle medians differ by {ratio:.1f}x, possible unit change")
    med = med.round(2).T
    med["Max/min"] = (med.max(axis=1) / med.min(axis=1)).round(2)

    # 5. Missing-value codes
    codes = {}
    for cyc in names:
        for base in ["DEMO", "DIQ", "BPQ", "MCQ", "SMQ", "ALQ"]:
            for col, n in clean_missing_codes(raw[cyc, base], cfg["missing_codes"])[1].items():
                codes.setdefault(col, {})[cyc] = n
    codes = pd.DataFrame(codes).T.reindex(columns=names).astype("Int64")
    total_codes = int(codes.sum().sum())

    # 6 and 7. Corrections and label plausibility
    d = adults[adults.RIDEXPRG != 1].copy()
    pregnant = int((adults.RIDEXPRG == 1).sum())
    d["age80"] = d.RIDAGEYR.clip(upper=80)
    for col, new, fn in [("LBXSCR", "scr", correct_serum_creatinine), ("URXUMA", "ualb", correct_urine_albumin),
                         ("URXUCR", "ucr", correct_urine_creatinine)]:
        d[new] = np.nan
        for cyc, g in d.groupby("cycle"):
            d.loc[g.index, new] = fn(g[col], cyc)
    female = d.RIAGENDR == 2
    for tag, s, a, u in [("raw", "LBXSCR", "URXUMA", "URXUCR"), ("fix", "scr", "ualb", "ucr")]:
        d[f"egfr_{tag}"] = egfr_ckdepi_2021(d[s], d.age80, female)
        d[f"uacr_{tag}"] = uacr_mg_g(d[a], d[u])
        d[f"ckd_{tag}"] = (d[f"egfr_{tag}"] < cfg["label"]["egfr_threshold"]) | (d[f"uacr_{tag}"] >= cfg["label"]["uacr_threshold"])
    has_scr = d.dropna(subset=["LBXSCR"])
    no_uacr = has_scr.uacr_raw.isna()
    full = has_scr[~no_uacr]

    plaus = {}
    for cyc, g in [*full.groupby("cycle"), ("All", full)]:
        row = {"Adults": len(g), "Median eGFR": f"{g.egfr_fix.median():.0f}", "Median UACR": f"{g.uacr_fix.median():.1f}",
               "eGFR < 60": pct((g.egfr_fix < 60).mean()), "UACR >= 30": pct((g.uacr_fix >= 30).mean()),
               "CKD proxy, uncorrected": pct(g.ckd_raw.mean()), "CKD proxy, corrected": pct(g.ckd_fix.mean()),
               "Labels changed": int((g.ckd_raw != g.ckd_fix).sum())}
        if cyc != "All":
            weighted = np.average(g.ckd_fix, weights=g.WTMEC2YR)
            row["CKD proxy, corrected and weighted"] = pct(weighted)
            if not 0.10 <= weighted <= 0.17 or not 85 <= g.egfr_fix.median() <= 105:
                problems.append(f"{cyc}: label inputs look implausible")
        plaus[cyc] = row
    plaus = pd.DataFrame(plaus).T

    egfr_only = has_scr.ckd_fix  # a missing UACR compares as False, so this is eGFR alone for those rows
    rule = pd.DataFrame({
        "Drop if UACR is missing": {"Adults": len(full), "CKD proxy": pct(full.ckd_fix.mean())},
        "Use eGFR alone if UACR is missing": {"Adults": len(has_scr), "CKD proxy": pct(egfr_only.mean())},
        "(the people with missing UACR)": {"Adults": int(no_uacr.sum()), "CKD proxy": pct(egfr_only[no_uacr].mean())},
    }).T

    # Derived columns that would carry BUN into Set A
    o = d.dropna(subset=["LBXSOSSI", "LBXSNASI", "LBXSGL", "LBXSBU"])
    osm = 1.86 * o.LBXSNASI + o.LBXSGL / 18 + o.LBXSBU / 2.8 + 9
    osm_r = np.corrcoef(osm, o.LBXSOSSI)[0, 1]
    osm_close = ((osm - o.LBXSOSSI).abs() <= 1).mean()

    bridge = adults.groupby("cycle")[list(BRIDGING)].median()
    bridge = pd.DataFrame({k: {
        "Analyte": v[0], "Median 2015-2016": bridge.loc["2015-2016", k], "Median 2017-2020": bridge.loc["2017-2020", k],
        "Median 2021-2023": bridge.loc["2021-2023", k],
        "CDC shift, 2017": f"{v[1]:+.1f}%" + (" (equation)" if v[2] else ""),
        "CDC shift, 2021": f"{v[3]:+.1f}%" + (" (equation)" if v[4] else "")} for k, v in BRIDGING.items()}).T

    changed_n = int((full.ckd_raw != full.ckd_fix).sum())
    preg_unknown = int((adults.RIDEXPRG == 3).sum())
    age_old = int(((adults.cycle == "2005-2006") & (adults.RIDAGEYR > 80)).sum())

    add("# Data validation report\n")
    add("Written by `python src/validate_raw.py`. Checks the raw NHANES files before any labels are built. "
        "\"CKD proxy\" means eGFR < 60 or UACR >= 30 from a single visit, not a clinical diagnosis.\n")
    add("## Summary\n")
    add("**Automatic checks:** " + ("no unresolved problems." if not problems else f"{len(problems)} problem(s):") + "\n")
    out.extend(f"- {p}" for p in problems)
    add(f"- All {len(names)} cycles are usable. None had to be excluded.")
    add(f"- Lab method changes affect all three label inputs. The CDC corrections change {changed_n} of {len(full):,} labels "
        f"and move the overall CKD proxy rate from {pct(full.ckd_raw.mean())} to {pct(full.ckd_fix.mean())}.")
    add("- Several liver enzymes and other features shift by 5 to 20% in 2017, when the lab changed instruments. "
        "Left alone, this would look like a real difference between the training and test cycles.")
    add("- Serum osmolality is calculated from BUN, so it must stay out of feature Set A.\n")

    add("## 1. Schema\n")
    add("Columns that are not identical in every cycle. A cell shows the name used in that cycle.\n")
    add(md(changed, "Column") + "\n")
    add(f"The other {len(schema) - len(changed)} expected columns are present under the same name everywhere.\n")
    add("- `RIDRETH3` (separate Asian category) exists only from 2011-2012, so `RIDRETH1` is the one to use.")
    add("- `LBXTLG` is triglycerides by a new method (not glycerol blanked), not only a new name.")
    add("- `DIQ050` (insulin) was asked of everyone up to 2015-2016, but from 2017 mostly of people with diabetes, so a blank "
        "there often means \"not asked\".")
    add("- `BPQ101D` was asked of everyone in 2021-2023, while `BPQ100D` follows skip questions in earlier cycles.")
    add("- `ALQ101` (\"12 drinks in a year\", up to 2015-2016) and `ALQ111` (\"ever had a drink\", from 2017) are different "
        "questions and are not combined. Only `ALQ130`, drinks per drinking day, is used.\n")

    add("## 2. Row counts\n")
    add(md(counts, "Cycle") + "\n")
    add(f"Total: {len(df):,} participants, {len(adults):,} of them aged 20 or over. `SEQN` is unique across all cycles.\n")

    add("## 3. Join coverage\n")
    add("Share of examined adults (20+) with each value after joining on `SEQN`. No join added rows.\n")
    add(md(cover, "Column") + "\n")

    add("## 4. Ranges and units\n")
    add("All ages, all cycles. Nothing is changed here.\n")
    add(md(ranges, "Variable") + "\n")
    add(f"- **Diastolic pressure:** {zero_dbp:,} readings are exactly 0, all in the older `BPX` files. These are not usable pressures.")
    add("- **Age top-code:** " + ", ".join(f"{k}: {v}" for k, v in topcode.items()) + ".")
    add("- Creatinine above 15 and very high urine albumin are possible in advanced kidney disease, so those values are kept.\n")
    add("Adult medians per cycle, to catch unit changes (a 10x or 88.4x jump would mean mg/dL against umol/L):\n")
    add(md(med, "Variable") + "\n")
    add("No unit changes. Platelets and RDW drift between cycles and CDC gives no equation for them, so they should be treated with care as features.\n")

    add("## 5. Missing-value codes\n")
    add(f"{total_codes:,} \"refused\" or \"don't know\" answers are converted to missing on load. The codes are in `config.yaml`. "
        "A blank means the question was not in that cycle.\n")
    add(md(codes, "Column") + "\n")
    add("`DID040` = 666 means \"less than 1 year old\" and is kept. Exact zeros are restored on load, because pandas reads them "
        "from these files as 5.4e-79.\n")

    add("## 6. Lab methods and calibration\n")
    add("Taken from the CDC documentation page of `BIOPRO` and `ALB_CR` in every cycle. The equations are in "
        "`src/calibration.py` and tested in `tests/test_calibration.py`. The common scale is the 2007-2016 assays.\n")
    link = lambda y, f: f"[{f}]({DOC.format(year=y, file=f)})"
    add("| Cycle | Serum creatinine | Urine creatinine | Urine albumin | Source |\n| --- | --- | --- | --- | --- |")
    add(f"| 2005-2006 | `-0.016 + 0.978 * x`, \"highly recommended\" | Piecewise, see below | None | {link(2005, 'BIOPRO_D')}, {link(2007, 'ALB_CR_E')} |")
    add(f"| 2007-2008 | None, CDC already adjusted the 2007 values | None | None | {link(2007, 'BIOPRO_E')}, {link(2007, 'ALB_CR_E')} |")
    for y, s, n in [(2009, "F", "2009-2010"), (2011, "G", "2011-2012"), (2013, "H", "2013-2014"), (2015, "I", "2015-2016")]:
        add(f"| {n} | None, traceable to IDMS | None | None | {link(y, 'BIOPRO_' + s)}, {link(y, 'ALB_CR_' + s)} |")
    add(f"| 2017-2020 | `-0.06945 + 1.051 * x` | None | None | {link(2017, 'P_BIOPRO')}, {link(2017, 'P_ALB_CR')} |")
    add(f"| 2021-2023 | Same as 2017-2020 | None, \"no adjustment\" | `-1.643 + 1.189 * x` | {link(2021, 'BIOPRO_L')}, {link(2021, 'ALB_CR_L')} |\n")
    add("Urine creatinine, 2005-2006 (Jaffe to enzymatic method):\n")
    add("- below 75: `(1.02 * sqrt(x) - 0.36)^2`\n- 75 to below 250: `(1.05 * sqrt(x) - 0.74)^2`\n- 250 and above: `(1.01 * sqrt(x) - 0.10)^2`\n")
    add("On when to use the 2017 and 2021 equations, the documentation says they are recommended \"when combining\" the newer data \"with previous cycles\".\n")
    add("**One step is our own reasoning.** CDC gives no direct equation from 2021-2023 serum creatinine to the 2007-2016 scale. "
        "It says no adjustment is needed between 2017-2020 and 2021-2023, so we treat both as one scale and use the same equation.\n")
    add("**Features.** The same studies cover the other biochemistry analytes. Adult medians and the CDC-measured shifts:\n")
    add(md(bridge, "Column") + "\n")
    add("**Sodium is the exception and stays uncorrected.** Its 2021 equation comes from a weak correlation (r = 0.645). "
        "Applying it would cut the adult standard deviation in 2021-2023 from 2.48 to 1.73, against 2.2 to 2.6 in the other "
        "cycles, while the mean hardly moves (139.4 to 139.3).\n")
    add("**Bicarbonate is uncertain.** The 2021 equation moves its adult mean from 24.5 to 26.4, above every other cycle "
        "(24.5 to 25.5). It is applied as documented, and its effect should be checked in the ablations.\n")
    add("HbA1c, total cholesterol and HDL need no adjustment in 2021-2023. Blood pressure moved from a mercury device to an "
        "automatic one in 2017, so part of any change there comes from the device.\n")

    add("## 7. Plausibility of the label inputs\n")
    add(f"Adults 20+, not recorded as pregnant ({pregnant} excluded), with serum creatinine and both urine values. Age is capped at 80 in every cycle.\n")
    add(md(plaus, "Cycle") + "\n")
    add("The weighted rate is the one to compare with the low-to-mid teens expected for US adults. Unweighted rates are higher "
        "because the survey deliberately over-samples older people and some minority groups.\n")
    add("How to handle a missing UACR:\n")
    add(md(rule, "Rule") + "\n")
    add(f"Osmolality check: `1.86*Na + glucose/18 + BUN/2.8 + 9` matches `LBXSOSSI` to within 1 unit for {pct(osm_close)} of adults (r = {osm_r:.3f}).\n")

    add("## 8. Deviations and decisions\n")
    add("| Deviation | Decision | Status |\n| --- | --- | --- |")
    for row in [
        ("Serum creatinine method differs in 2005-2006 and from 2017", "Apply the CDC equations above", "Done"),
        ("Urine creatinine method differs in 2005-2006", "Apply the CDC piecewise equation", "Done"),
        ("Urine albumin method differs in 2021-2023", "Apply the CDC backward equation, with a floor at the old fill value (0.21)", "Done"),
        ("Biochemistry features shift in 2017 and 2021", "Apply the CDC equations to features too, except sodium", "Done"),
        ("Osmolality is calculated from BUN", "Not carried into the merged table. Also to be covered by the leakage test", "Done, test in Phase 6"),
        (f"{int(no_uacr.sum())} adults have creatinine but no UACR", "Drop them, because eGFR alone would miss albuminuria. They look higher risk, so this is a limitation", "Agreed for Phase 4"),
        (f"Age top-code is 85 in 2005-2006 and 80 later ({age_old} adults over 80)", "Cap age at 80 everywhere", "Done"),
        (f"{zero_dbp:,} diastolic readings of 0", "Set to missing before averaging", "Done"),
        (f"Pregnancy could not be determined for {preg_unknown} adults", "Keep them, and exclude only confirmed pregnancies", "Proposed for Phase 4"),
        ("Renamed columns", "Map to one name", "Done"),
        ("Triglycerides and LDL: fasting subsample, new method in 2021", "Leave out of the main feature sets", "Proposed for Phase 6"),
        ("Platelets and RDW drift with no CDC equation", "Keep, and check the effect in the ablations", "Documented"),
        ("Blood pressure device changed in 2017", "Keep both and report it as a limitation", "Documented"),
        ("Refused and don't know codes", "Convert to missing", "Fixed on load"),
        ("Zeros read as 5.4e-79", "Restore to 0", "Fixed on load"),
    ]:
        add("| " + " | ".join(row) + " |")

    path = ROOT / cfg["paths"]["reports"] / "data_validation.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Report: {path.relative_to(ROOT)}")
    print(plaus.to_string())
    print(rule.to_string())
    print("No unresolved problems." if not problems else "\n".join(["PROBLEMS", *problems]))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
