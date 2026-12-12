"""Integrity checks on the raw NHANES files.

Usage (from the project folder):
    python src/check_raw.py

Read-only. Every file must be a real XPT file (not an HTML error page), parse
fully, contain SEQN with no missing or duplicated values, and match the size
and SHA-256 in data/raw/MANIFEST.csv. Exits with 1 if anything fails.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def check_file(path: Path, expected: pd.Series | None) -> tuple[str, int]:
    """Return (problem, rows). The problem is an empty string if the file is fine."""
    data = path.read_bytes()
    head = data[:200].lower()
    if len(data) <= 1024:
        return "too small", 0
    if b"<html" in head or b"<!doctype" in head:
        return "HTML page", 0
    if len(data) % 80:
        return "truncated (XPT files are made of 80-byte records)", 0
    if expected is None:
        return "not in manifest", 0
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        return "does not match manifest", 0
    try:
        df = pd.read_sas(path, format="xport", encoding="infer")
    except Exception as e:
        return f"unreadable: {e}", 0
    if "SEQN" not in df:
        return "no SEQN column", len(df)
    if df["SEQN"].isna().any():
        return "missing SEQN values", len(df)
    if df["SEQN"].duplicated().any():
        return f"{df['SEQN'].duplicated().sum()} duplicated SEQN", len(df)
    return "", len(df)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw = ROOT / cfg["paths"]["raw"]
    manifest = pd.read_csv(raw / "MANIFEST.csv").set_index(["cycle", "file"])

    table, problems, warnings, size, n_files = {}, [], [], 0, 0
    for c in cfg["cycles"]:
        row = {}
        required = cfg["files"]["required"] + [c["bp_file"]]
        for base in required + cfg["files"]["optional"]:
            name = f"{c['prefix']}{base}{c['suffix']}"
            path = raw / c["cycle"] / f"{name}.xpt"
            col = "BPX/BPXO" if base == c["bp_file"] else base
            if not path.exists():
                row[col] = "MISSING"
                (problems if base in required else warnings).append(f"{c['cycle']} {name}: missing")
                continue
            key = (c["cycle"], name)
            problem, rows = check_file(path, manifest.loc[key] if key in manifest.index else None)
            row[col] = "BAD" if problem else str(rows)
            size += path.stat().st_size
            n_files += 1
            if problem:
                problems.append(f"{c['cycle']} {name}: {problem}")
        table[c["cycle"]] = row

    print("Rows per file (a number means the file passed every check):\n")
    print(pd.DataFrame(table).to_string())
    print(f"\n{n_files} files checked, {size / 1e6:.1f} MB on disk")
    for w in warnings:
        print("Warning, optional file", w)
    for p in problems:
        print("PROBLEM", p)
    print("All checks passed." if not problems else f"{len(problems)} problem(s) found.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
