"""Shared helpers: config, raw file access and missing-value codes."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def read_raw(cfg: dict, cycle: dict, base: str) -> pd.DataFrame:
    """Read one raw file. `base` is e.g. "DEMO", or "BP" for the cycle's blood pressure file."""
    base = cycle["bp_file"] if base == "BP" else base
    path = ROOT / cfg["paths"]["raw"] / cycle["cycle"] / f"{cycle['prefix']}{base}{cycle['suffix']}.xpt"
    df = pd.read_sas(path, format="xport", encoding="infer")
    # pandas decodes an exact zero in SAS transport files as 5.4e-79. Put the zeros back.
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-70, 0.0)
    df["SEQN"] = df["SEQN"].astype("int64")
    return df


def clean_missing_codes(df: pd.DataFrame, codes: dict[str, list]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Turn "refused" and "don't know" answers into NaN. Returns the data and a count per column."""
    df, log = df.copy(), {}
    for col, values in codes.items():
        if col in df:
            hit = df[col].isin(values)
            log[col] = int(hit.sum())
            df[col] = df[col].mask(hit)
    return df, log


def markdown_table(df: pd.DataFrame, index_name: str = "") -> str:
    """Markdown table, index included."""
    rows = [[index_name, *map(str, df.columns)], ["---"] * (len(df.columns) + 1)]
    rows += [[str(i), *("" if pd.isna(v) else str(v) for v in r)] for i, r in zip(df.index, df.values.tolist())]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def pct(x) -> str:
    return f"{100 * x:.1f}%"
