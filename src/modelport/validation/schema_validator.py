from __future__ import annotations

from typing import Any, Literal

from jsonschema import Draft202012Validator, SchemaError

from modelport.core.input_contract import InputContract
from modelport.core.output_contract import OutputContract
from modelport.validation.errors import FieldError, ValidationResult


class SchemaValidator:
    """Validate runtime payloads against a JSON Schema contract."""

    def __init__(
        self,
        contract: InputContract | OutputContract,
        validator_type: Literal["input", "output"] = "input",
    ):
        self._contract = contract
        self._validator_type = validator_type
        try:
            Draft202012Validator.check_schema(contract.json_schema)
        except SchemaError as exc:
            raise ValueError(
                f"Invalid {validator_type} JSON Schema: {exc.message}"
            ) from exc
        self._validator = Draft202012Validator(contract.json_schema)

    def validate(self, payload: dict[str, Any]) -> ValidationResult:
        errors: list[FieldError] = []
        for error in sorted(
            self._validator.iter_errors(payload), key=lambda e: str(e.path)
        ):
            field_path = ".".join(str(part) for part in error.path) or "<root>"
            errors.append(
                FieldError(
                    field_path=field_path,
                    message=error.message,
                    suggestion=self._build_suggestion(field_path, error.validator),
                )
            )
        return ValidationResult(valid=not errors, errors=tuple(errors))

    def _build_suggestion(self, field_path: str, validator: Any) -> str:
        if self._validator_type == "input":
            if validator == "required":
                return f"Provide required field near `{field_path}`."
            if validator == "type":
                return f"Use the expected JSON type for `{field_path}`."
            return "Check payload against the input schema."
        else:  # output
            if validator == "required":
                return f"Include required output field near `{field_path}`."
            if validator == "type":
                return f"Return expected JSON type for `{field_path}`."
            return "Return output that matches the declared output schema."
