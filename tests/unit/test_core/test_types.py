from modelport.core.types import Modality, TaskType


def test_enums_are_string_like() -> None:
    assert str(TaskType.BINARY_CLASSIFICATION) == "binary_classification"
    assert Modality.TEXT.value == "text"
