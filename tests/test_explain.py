import pandas as pd
import pytest

from explain import GROUPS, NAMES, group_importance
from features import feature_names


def test_every_feature_has_a_name_and_one_topic():
    grouped = sum(GROUPS.values(), [])
    assert sorted(grouped) == sorted(feature_names("A")) == sorted(NAMES)


def test_group_importance_adds_features_before_taking_the_size():
    values = pd.DataFrame(0.0, index=[0, 1], columns=feature_names("A"))
    values["RIDAGEYR"] = [1.0, -1.0]
    values["LBXGH"], values["LBXSGL"] = [0.5, 0.5], [-0.5, 0.5]  # cancel for the first person
    share = group_importance(values)
    assert share["Age"] == pytest.approx(1 / 1.5)
    assert share["Diabetes and glucose"] == pytest.approx(0.5 / 1.5)
