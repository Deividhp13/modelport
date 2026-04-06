from modelport.utils import normalize_feature_name


def test_normalize_feature_name_already_valid() -> None:
    assert normalize_feature_name("feature_1") == "feature_1"


def test_normalize_feature_name_spaces() -> None:
    assert normalize_feature_name("my feature") == "my_feature"


def test_normalize_feature_name_special_characters() -> None:
    assert normalize_feature_name("feature.name!") == "feature_name"


def test_normalize_feature_name_leading_digit() -> None:
    assert normalize_feature_name("1feature") == "_1feature"


def test_normalize_feature_name_empty() -> None:
    assert normalize_feature_name("") == "_field"


def test_normalize_feature_name_only_specials() -> None:
    assert normalize_feature_name("!!!") == "_field"


def test_normalize_feature_name_whitespace() -> None:
    assert normalize_feature_name("  name  ") == "name"


def test_normalize_feature_name_collapses_runs() -> None:
    assert normalize_feature_name("a...b") == "a_b"
