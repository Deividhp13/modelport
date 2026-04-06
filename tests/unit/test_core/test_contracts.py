import pytest
from pydantic import ValidationError

from modelport.core.input_contract import FieldDescription


def test_field_description_requires_name() -> None:
    with pytest.raises(ValidationError):
        FieldDescription(name="", description="x")
