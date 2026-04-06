# validation — Schema Enforcement

The `validation` module enforces JSON Schema validation on inputs and outputs at runtime. It ensures data integrity before model invocation and validates predictions against declared contracts.

## Objective

Provide structured, agent-friendly validation errors that help LLMs understand and correct malformed payloads.

## Files

### `errors.py` — Error Types

**Purpose**: Define structured validation error types.

**Key Classes**:

- `FieldError` — Single field validation error
  - `field_path` — Dot-notation path to the invalid field
  - `message` — Human-readable error description
  - `suggestion` — Optional guidance for fixing the error

- `ValidationResult` — Container for validation outcome
  - `valid` — Boolean success flag
  - `errors` — Tuple of `FieldError` instances

- `CapabilityValidationError(ValueError)` — Exception raised when validation fails
  - `result` — The `ValidationResult` with all errors

**Design Notes**:
- Immutable (`frozen=True`) for thread safety
- `CapabilityValidationError` inherits from `ValueError` for Pythonic error handling

---

### `schema_validator.py` — Unified Schema Validator

**Purpose**: Validate input or output payloads against contract schemas.

**Key Class**: `SchemaValidator`

**Constructor**:
- `contract: InputContract | OutputContract` — The contract to validate against
- `validator_type: Literal["input", "output"]` — Controls error message suggestions

**Methods**:
- `validate(payload: dict) -> ValidationResult` — Validate a payload, return structured result

**Behavior**:
- Uses `jsonschema.Draft202012Validator` for validation
- Collects all errors (not just first)
- Sorts errors by field path for deterministic output
- Generates contextual suggestions based on error type and validator type:
  - For "input" validator:
    - `"required"` → "Provide required field near `{path}`."
    - `"type"` → "Use the expected JSON type for `{path}`."
    - Default → "Check payload against the input schema."
  - For "output" validator:
    - `"required"` → "Include required output field near `{path}`."
    - `"type"` → "Return expected JSON type for `{path}`."
    - Default → "Return output that matches the declared output schema."

**Example**:
```python
from modelport import Capability
from modelport.validation.schema_validator import SchemaValidator

capability = Capability.from_model(...)
validator = SchemaValidator(capability.input_contract, validator_type="input")

result = validator.validate({"amount": 100})  # missing 'country'
if not result.valid:
    for error in result.errors:
        print(f"{error.field_path}: {error.message}")
        if error.suggestion:
            print(f"  Suggestion: {error.suggestion}")
```

---

## Integration with Capability

```python
class Capability:
    def _validate_input_or_raise(self, payload):
        result = self.validate_input(payload)
        if not result.valid:
            raise CapabilityValidationError(result)
    
    def _validate_output_or_raise(self, payload):
        result = self.validate_output(payload)
        if not result.valid:
            raise CapabilityValidationError(result)
    
    def invoke(self, payload):
        self._validate_input_or_raise(payload)
        output = self._backend.predict(payload)
        self._validate_output_or_raise(output)
        return output
```

## Error Example

Given schema:
```json
{
  "type": "object",
  "properties": {
    "amount": {"type": "number"},
    "country": {"type": "string"}
  },
  "required": ["amount", "country"]
}
```

Invalid payload:
```python
{"amount": "one hundred"}
```

Validation result:
```python
ValidationResult(
    valid=False,
    errors=(
        FieldError(
            field_path="amount",
            message="'one hundred' is not of type 'number'",
            suggestion="Use the expected JSON type for `amount`."
        ),
        FieldError(
            field_path="<root>",
            message="'country' is a required property",
            suggestion="Provide required field near `<root>`."
        )
    )
)
```

## Design Principles

1. **Agent-Friendly**: Errors include suggestions LLMs can act on
2. **Structured**: All errors are typed, not strings
3. **Comprehensive**: Collect all errors, not just first
4. **Deterministic**: Sorted by path for reproducibility
