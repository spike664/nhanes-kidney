"""The label is built from creatinine and urine albumin. Neither may reach the model, in any form."""
import numpy as np
import pandas as pd
import pytest

from features import BUN, feature_names, linear_preprocessor, make_features
from labels import LABEL_COLUMNS
from split import cv_folds, load_cohort, split_cohort
from utils import ROOT, load_config

CFG = load_config()
COHORT = ROOT / CFG["paths"]["processed"] / "cohort.parquet"
needs_data = pytest.mark.skipif(not COHORT.exists(), reason="run the pipeline first")

# Label inputs and results, other names for them, cystatin C, the kidney disease question,
# and columns that identify the person or the survey rather than describe health.
FORBIDDEN = set(LABEL_COLUMNS) | {"LBDSCRSI", "URXUMS", "URXCRS", "URDACT", "LBXSCYC", "SSCYST", "KIQ022"}
NOT_HEALTH = {"SEQN", "cycle", "exam_weight", "SDMVPSU", "SDMVSTRA", "RIDSTATR", "RIDEXPRG"}
HAS_BUN = {BUN, "LBDSBUSI", "LBXSOSSI", "LBDSOSSI"}  # osmolality is calculated from BUN


@pytest.fixture(scope="module")
def cohort():
    return load_cohort(CFG)


@pytest.mark.parametrize("feature_set", ["A", "B"])
def test_no_forbidden_names(feature_set):
    names = feature_names(feature_set)
    assert len(names) == len(set(names))
    assert not set(names) & (FORBIDDEN | NOT_HEALTH)
    for word in ("egfr", "uacr", "creat", "cystatin", "kidney", "ckd"):
        assert not [n for n in names if word in n.lower()]


def test_only_set_b_has_bun():
    assert not set(feature_names("A")) & HAS_BUN
    assert set(feature_names("B")) - set(feature_names("A")) == {BUN}


def test_race_can_be_left_out():
    assert not [n for n in feature_names("A", race=False) if n.startswith("race")]


@needs_data
@pytest.mark.parametrize("feature_set,banned", [("A", FORBIDDEN | HAS_BUN), ("B", FORBIDDEN)])
def test_features_do_not_depend_on_banned_columns(cohort, feature_set, banned):
    """Scramble every banned column. If any feature changes, it was using one of them."""
    sample = cohort.sample(2000, random_state=CFG["seed"])
    scrambled = sample.assign(**{c: np.nan for c in banned & set(sample.columns)})
    before = make_features(sample, feature_set, CFG["implausible"])
    after = make_features(scrambled, feature_set, CFG["implausible"])
    pd.testing.assert_frame_equal(before, after)


@needs_data
@pytest.mark.parametrize("feature_set", ["A", "B"])
def test_no_feature_is_a_copy_of_a_label_input(cohort, feature_set):
    x = make_features(cohort, feature_set, CFG["implausible"])
    for target in ["LBXSCR", "egfr", "URXUMA", "URXUCR", "uacr"]:
        corr = x.corrwith(cohort[target], method="spearman").abs()
        assert corr.max() < 0.8, f"{corr.idxmax()} tracks {target}"


@needs_data
def test_splits_share_no_person_and_run_forward_in_time(cohort):
    parts = split_cohort(cohort, CFG)
    ids = [set(p["SEQN"]) for p in parts.values()]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    assert parts["train"]["cycle"].max() < parts["validation"]["cycle"].min()
    assert parts["validation"]["cycle"].max() < parts["test"]["cycle"].min()


@needs_data
def test_folds_do_not_share_people_or_locations(cohort):
    train = split_cohort(cohort, CFG)["train"]
    area = train["SDMVSTRA"] * 10 + train["SDMVPSU"]
    for fit, held in cv_folds(train, CFG["seed"]):
        assert not set(train.SEQN.iloc[fit]) & set(train.SEQN.iloc[held])
        assert not set(area.iloc[fit]) & set(area.iloc[held])


@needs_data
def test_preprocessing_is_fitted_on_training_data_only(cohort):
    parts = split_cohort(cohort, CFG)
    train, test = (make_features(parts[k], "B", CFG["implausible"]) for k in ("train", "test"))
    prep = linear_preprocessor(list(train.columns)).fit(train)
    numeric = prep.named_transformers_["numeric"]
    cols = list(prep.transformers_[0][2])
    np.testing.assert_allclose(numeric[0].statistics_, train[cols].median())
    out = prep.transform(test)
    assert np.isfinite(np.asarray(out, float)).all()
