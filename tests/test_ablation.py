from ablation import VARIANTS
from features import feature_names


def test_variants_only_remove_real_features():
    for feature_set, removed in VARIANTS.values():
        assert len(removed) == len(set(removed))
        assert set(removed) <= set(feature_names(feature_set))


def test_no_blood_tests_variant_has_none_left():
    left = set(feature_names("A")) - set(VARIANTS["Without blood tests"][1])
    assert not [c for c in left if c.startswith(("LBX", "LBD"))]
    assert "non_hdl_cholesterol" not in left
