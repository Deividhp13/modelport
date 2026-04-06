# Contributing to modelport

Thank you for your interest in contributing to modelport! This document provides guidelines and instructions for contributing to the project.

## Getting Started

- Python 3.12+
- `uv` package manager (install from https://docs.astral.sh/uv/)

### Local Development Setup

1. Clone the repository:
```bash
git clone https://github.com/Deividhp13/modelport.git
cd modelport
```

2. Install dependencies and activate the virtual environment:
```bash
uv sync
```

3. Verify installation:
```bash
uv run pytest tests/ -q
uv run mypy src/modelport/
uv run ruff check src/modelport/ tests/
```

## Development Workflow

### Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/unit/test_core/test_capability.py -v

# Run with coverage
uv run pytest tests/ --cov=src/modelport --cov-report=term-missing
```

**Coverage Requirement**: Maintain 80%+ test coverage. All new features must include tests.

### Code Quality

Before committing, ensure code passes all quality checks:

```bash
# Type checking
uv run mypy src/modelport/

# Linting
uv run ruff check src/modelport/ tests/

# Format check (read-only)
uv run ruff format --check src/modelport/ tests/
```

### Making Changes

1. **Create a feature branch**:
```bash
git checkout -b feature/your-feature-name
```

2. **Make your changes** following these guidelines:
   - Add or update tests for new functionality
   - Update docstrings following existing patterns
   - Keep commits focused and descriptive
   - Test locally before pushing

3. **Run quality checks**:
```bash
uv run pytest tests/ -v
uv run mypy src/modelport/
uv run ruff check src/modelport/ tests/
```

4. **Commit with clear messages**:
```bash
git commit -m "Brief description of changes

Longer explanation if needed. Reference issues with #123."
```

## Architecture Overview

modelport is a lean, focused library for turning ML models into MCP tools. The architecture consists of five main modules working together:

### Key Directories

- `src/modelport/core/` — Domain models and contracts
  - `Capability` — Main user interface
  - Contracts: `Identity`, `InputContract`, `OutputContract`, `IntentOfUse`, `GovernancePolicy`
  - Execution semantics: `RetryPolicy`, `RateLimitPolicy`, `ExecutionSemantics`
  - Error handling: `CapabilityError`, `ErrorCode`, `ErrorRecoverability`
  - Type enums: `TaskType`, `Modality`, `PredictionType`

- `src/modelport/runtime/` — Model execution and schema inference
  - `adapters/base.py` — `ModelBackend` abstract interface
  - `adapters/{sklearn,xgboost,lightgbm,callable}.py` — Framework-specific backends
  - `schema_inferrer.py` — Auto-detect schemas and resolve backends

- `src/modelport/validation/` — Input/output validation
  - `errors.py` — `FieldError`, `ValidationResult`, `CapabilityValidationError`
  - `schema_validator.py` — Core validation with agent-friendly suggestions
  - `input_validator.py`, `output_validator.py` — Backward-compat aliases

- `src/modelport/server/` — MCP integration
  - `mcp_server.py` — `MCPCapabilityServer` for exposing tools

- Top-level modules:
  - `__init__.py` — Public API (19 exports)
  - `utils.py` — Shared utilities (`normalize_feature_name`)
  - `logging.py` — Logging configuration (private)

- `tests/` — Unit and integration tests (90 tests, 89.34% coverage)
- `docs/` — Module documentation
  - `/docs/README.md` — Architecture overview
  - `/docs/core/README.md` — Core module details
  - `/docs/runtime/README.md` — Runtime & backends
  - `/docs/validation/README.md` — Validation system
  - `/docs/server/README.md` — MCP serving
  - `/docs/top-level.md` — Public API & utilities
  - `/docs/MODULES.md` — Complete file-by-file reference
- `examples/` — Example scripts and workflows

### Design Principles

1. **MCP-First**: modelport is designed around MCP integration as the primary interface.
2. **Type Safety**: All code uses type hints. mypy must pass with strict settings.
3. **Immutability**: All contracts use `frozen=True` for thread safety and predictability.
4. **Structured Errors**: Use `CapabilityError` for agent-friendly, recoverable error handling.
5. **Lean Design**: Only features directly supporting "turn any ML model into an MCP tool in 3 lines".
6. **Strategy Pattern**: Backends are interchangeable; no inheritance hierarchies.
7. **Duck Typing**: Framework detection via `hasattr()` checks, not marker classes.
8. **Backward Compatible**: Old APIs (e.g., `InputValidator`) work alongside new ones.

## Adding Features

### Adding a New Backend

To support a new ML framework (e.g., PyTorch, TensorFlow), you'll need to:

1. **Create backend adapter** in `src/modelport/runtime/adapters/my_framework.py`:
```python
from modelport.runtime.adapters.base import ModelBackend

class MyFrameworkBackend(ModelBackend):
    def __init__(self, model, feature_order=None):
        self._model = model
        self._feature_order = feature_order
    
    def predict(self, payload: dict) -> dict:
        # Framework-specific prediction logic
        result = self._model.predict(payload)
        return {"prediction": result}
```

2. **Create schema inferrer** in the same file:
```python
class MyFrameworkSchemaInferrer:
    def can_handle(self, model):
        # Duck-typing check for your framework
        return hasattr(model, 'predict') and hasattr(model, 'my_framework_marker')
    
    def infer(self, model, **kwargs):
        # Auto-detect input/output schemas from model attributes
        from modelport import InputContract, OutputContract
        
        return {
            "input_contract": InputContract(json_schema={...}),
            "output_contract": OutputContract(json_schema={...})
        }
```

3. **Register in `schema_inferrer.py`**:
   - Add an instance of `MyFrameworkSchemaInferrer` to the `_inferrers` list
   - Add backend factory logic to `resolve_backend()` to create `MyFrameworkBackend` instances

4. **Export from `adapters/__init__.py`**:
```python
from modelport.runtime.adapters.my_framework import MyFrameworkBackend

__all__ = [..., "MyFrameworkBackend"]
```

5. **Add comprehensive tests** in `tests/unit/test_runtime/test_my_framework.py`:
   - Test schema inference for various model types
   - Test prediction with valid/invalid inputs
   - Test error handling

6. **Update optional dependencies** in `pyproject.toml`:
```toml
[project.optional-dependencies]
my-framework = ["my-framework-package>=1.0"]
```

7. **Document in `docs/runtime/README.md`**:
   - Add adapter section with constructor, behavior, and example
   - Add inferrer class description

**Design Notes**:
- All backends must inherit from `ModelBackend`
- Only `predict()` is required; async methods have efficient defaults
- Use duck-typing in schema inferrers (not isinstance checks)
- Inferrers and backends are hardcoded, not plugins
- See `/docs/MODULES.md` for complete architecture reference

### Adding Error Handling

Use `CapabilityError` for all error scenarios:

```python
from modelport.core.errors import CapabilityError, ErrorCode, ErrorRecoverability

# Validation error
raise CapabilityError.from_validation_error(
    message="Input validation failed",
    details={"validation_errors": [...]},
    recoverable=ErrorRecoverability.FATAL
)

# Rate limit error (recoverable)
raise CapabilityError.from_rate_limit(
    retry_after=60,
    recoverable=ErrorRecoverability.RECOVERABLE,
)
```

### Updating Documentation

- **Module docs**: Update `docs/{module}/README.md` for changes to module structure
- **API docs**: Update docstrings in source code (used for auto-generated docs)
- **Examples**: Add new examples for new features
- **CHANGELOG**: Document changes for release notes

## Testing Guidelines

### Unit Tests

- Test one thing per test function
- Use descriptive test names: `test_<function>_<scenario>_<expected_result>`
- Mock external dependencies (backends, services)

### Integration Tests

- Test end-to-end workflows
- Use real backends where appropriate
- Test error conditions

### Example Tests

```python
def test_capability_validation_rejects_invalid_input():
    """Validation error is raised when input is invalid."""
    cap = Capability.from_model(
        model,
        capability_id="test",
        purpose="Test",
    )
    
    with pytest.raises(CapabilityValidationError) as exc_info:
        cap.invoke({"invalid_field": "value"})
    
    assert not exc_info.value.result.valid
```

## Pull Request Process

1. **Update your branch** with latest main:
```bash
git fetch origin
git rebase origin/main
```

2. **Create PR** with:
   - Clear title describing the change
   - Summary of what changed and why
   - Reference to related issues

3. **Ensure CI passes**:
   - All tests pass
   - Type checking passes (mypy)
   - Linting passes (ruff)
   - Coverage ≥ 80%

4. **Address review feedback** with new commits (don't amend)

5. **Rebase before merge** if needed for a clean history

## Code Style

- **Formatting**: Follow PEP 8
- **Type Hints**: All functions must have type hints
- **Docstrings**: Use Google-style docstrings for classes and public methods
- **Comments**: Explain *why*, not *what*. Code should be self-documenting.

### Example Docstring

```python
def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
    """Invoke the capability with a single input.
    
    Validates input against input contract, executes prediction through
    attached backend, and validates output against output contract.
    
    Args:
        payload: Input data as dict with keys matching input contract.
    
    Returns:
        Prediction result as dict.
    
    Raises:
        CapabilityValidationError: If input or output validation fails.
        TimeoutError: If the execution times out.
        RuntimeError: If no backend is attached or rate limit exceeded.
    """
```

## Release Process

Releases are tagged with semantic versioning (v0.5.0, etc.). The process:

1. Update `CHANGELOG.md` with release notes
2. Update version in `pyproject.toml` if needed
3. Create git tag: `git tag -a v0.5.0 -m "Release v0.5.0"`
4. Push tag: `git push origin v0.5.0`
5. Create GitHub release with changelog

## Questions or Issues?

- Check existing GitHub issues
- Review documentation in the `docs/` directory
- Open a new issue with clear description and minimal reproduction

Thank you for contributing! 🎉
