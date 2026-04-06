import pytest
from pydantic import ValidationError

from modelport.core.identity import Identity
from modelport.core.types import Modality, TaskType


def test_identity_semver_validation() -> None:
    Identity(
        id="m",
        name="model",
        version="1.2.3",
        task_type=TaskType.REGRESSION,
        modality=Modality.TABULAR,
    )

    with pytest.raises(ValidationError):
        Identity(
            id="m",
            name="model",
            version="1.2",
            task_type=TaskType.REGRESSION,
            modality=Modality.TABULAR,
        )


def test_identity_id_must_be_lowercase_slug() -> None:
    with pytest.raises(ValidationError):
        Identity(
            id="Fraud-Detector",
            name="model",
            version="1.0.0",
            task_type=TaskType.REGRESSION,
            modality=Modality.TABULAR,
        )
