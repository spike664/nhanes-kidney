"""Temporal split into training, validation and test cycles, and the CV folds.

Usage (from the project folder):
    python src/split.py

Prints the class balance and writes reports/split_summary.md.
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from features import feature_names, make_features
from utils import ROOT, load_config, markdown_table, pct

SPLITS = ("train", "validation", "test")


def load_cohort(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(ROOT / cfg["paths"]["processed"] / "cohort.parquet")


def split_cohort(cohort: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    parts = {name: cohort[cohort["cycle"].isin(cfg["split"][name])].reset_index(drop=True) for name in SPLITS}
    assert sum(map(len, parts.values())) == len(cohort), "every cycle must belong to exactly one split"
    assert cohort["SEQN"].is_unique, "a participant appears more than once"
    return parts


def load_split(cfg: dict, name: str, feature_set: str, race: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Features, label and the matching cohort rows for one split."""
    rows = split_cohort(load_cohort(cfg), cfg)[name]
    return make_features(rows, feature_set, cfg["implausible"], race), rows["ckd_proxy"], rows


def cv_folds(rows: pd.DataFrame, seed: int, n_splits: int = 5) -> list:
    """Stratified folds that keep each sampling area whole.

    Every participant has a single row, so nobody can be in two folds. Neighbours share a
    survey location and lab batches, so we keep each location in one fold as well.
    """
    area = rows["SDMVSTRA"].astype(int).astype(str) + "-" + rows["SDMVPSU"].astype(int).astype(str)
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(folds.split(rows, rows["ckd_proxy"], groups=area))


def main() -> None:
    cfg = load_config()
    parts = split_cohort(load_cohort(cfg), cfg)
    balance = pd.DataFrame({name: {
        "Cycles": f"{min(p.cycle)[:4]}-{max(p.cycle)[-4:]}", "Adults": len(p), "CKD proxy": int(p.ckd_proxy.sum()),
        "Rate": pct(p.ckd_proxy.mean()), "Median age": int(p.RIDAGEYR.median())} for name, p in parts.items()}).T

    train = parts["train"]
    folds = pd.DataFrame({f"Fold {i + 1}": {"Adults": len(held), "Rate": pct(train.ckd_proxy.iloc[held].mean())}
                          for i, (_, held) in enumerate(cv_folds(train, cfg["seed"]))}).T

    cleaned = {}
    for col, (low, high) in cfg["implausible"].items():
        cleaned[col] = {name: int(((p[col] < low) if low is not None else (p[col] > high)).sum()) for name, p in parts.items()}

    n_a, n_b = len(feature_names("A")), len(feature_names("B"))
    (ROOT / cfg["paths"]["reports"] / "split_summary.md").write_text("\n".join([
        "# Split summary\n", "Written by `python src/split.py`.\n",
        "## Class balance\n", markdown_table(balance, "Split") + "\n",
        "The model trains on the past and is tested on later cycles. The test set is used once, at the end.\n",
        "## Cross-validation folds (training cycles)\n", markdown_table(folds, "Fold") + "\n",
        "Stratified by label, with each survey location kept in a single fold.\n",
        "## Implausible values set to missing\n", markdown_table(pd.DataFrame(cleaned).T, "Column") + "\n",
        f"## Features\n\nSet A has {n_a} features. Set B has {n_b}: Set A plus BUN.",
    ]) + "\n", encoding="utf-8")
    print(balance.to_string(), "\n\n", folds.to_string(), "\n\n", pd.DataFrame(cleaned).T.to_string(), sep="")
    print(f"\nSet A: {n_a} features, Set B: {n_b}")


if __name__ == "__main__":
    main()
