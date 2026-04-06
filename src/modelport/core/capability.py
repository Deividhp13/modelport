"""Capability — the core abstraction for describing and running ML models."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import threading
import time
from collections import deque
from typing import Any

from loguru import logger
from pydantic import BaseModel, ConfigDict, PrivateAttr, model_validator

from modelport.core.execution import ExecutionSemantics
from modelport.core.governance import GovernancePolicy
from modelport.core.identity import Identity
from modelport.core.input_contract import FieldDescription, InputContract
from modelport.core.intent import IntentOfUse
from modelport.core.output_contract import OutputContract
from modelport.core.types import Modality, PredictionType, TaskType
from modelport.runtime.adapters.base import ModelBackend
from modelport.runtime.schema_inferrer import infer_schema_bundle, resolve_backend
from modelport.validation.errors import CapabilityValidationError, ValidationResult
from modelport.validation.schema_validator import SchemaValidator

_SHARED_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="modelport"
)


def _shutdown_executor():
    _SHARED_EXECUTOR.shutdown(wait=False)


atexit.register(_shutdown_executor)


def _is_pydantic_model_type(value: Any) -> bool:
    return isinstance(value, type) and issubclass(value, BaseModel)


def _schema_from_model(value: Any) -> dict[str, Any]:
    if _is_pydantic_model_type(value):
        return value.model_json_schema()
    if isinstance(value, BaseModel):
        return value.__class__.model_json_schema()
    raise TypeError("Expected a Pydantic model class or instance")


def _field_descriptions_from_schema(
    schema: dict[str, Any],
) -> tuple[FieldDescription, ...]:
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    required = set(schema.get("required", [])) if isinstance(schema, dict) else set()
    return tuple(
        FieldDescription(
            name=name,
            description=prop.get("description", f"Input field {name}"),
            required=name in required,
        )
        for name, prop in props.items()
        if isinstance(prop, dict)
    )


class Capability(BaseModel):
    """A self-describing ML model capability.

    Accepts flat arguments for the common case, or nested objects for full control.

    Flat usage::

        Capability(
            id="churn-predictor",
            purpose="Predict customer churn probability",
            input_schema={"tenure": {"type": "number"}},
            output_schema={"prediction": {"type": "number"}},
        )

    Full control::

        Capability(
            identity=Identity(id="...", ...),
            intent=IntentOfUse(purpose="..."),
            input_contract=InputContract(json_schema={...}),
            output_contract=OutputContract(json_schema={...}),
            governance=GovernancePolicy(owner="team"),
        )
    """

    model_config = ConfigDict(frozen=True)

    identity: Identity
    intent: IntentOfUse
    input_contract: InputContract
    output_contract: OutputContract
    execution: ExecutionSemantics = ExecutionSemantics()
    governance: GovernancePolicy

    _backend: ModelBackend | None = PrivateAttr(default=None)
    _input_validator: SchemaValidator | None = PrivateAttr(default=None)
    _output_validator: SchemaValidator | None = PrivateAttr(default=None)
    _request_times: deque[float] = PrivateAttr(default_factory=deque)
    _rate_limit_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _logger: Any = PrivateAttr(
        default_factory=lambda: logger.bind(component="capability")
    )

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        capability_id: str,
        purpose: str,
        name: str | None = None,
        version: str = "1.0.0",
        owner: str = "unknown",
        when_to_use: tuple[str, ...] = (),
        when_not_to_use: tuple[str, ...] = (),
        limitations: tuple[str, ...] = (),
        tags: tuple[str, ...] = (),
        feature_names: list[str] | None = None,
        field_descriptions: dict[str, str] | None = None,
        input_model: type[BaseModel] | BaseModel | None = None,
        output_model: type[BaseModel] | BaseModel | None = None,
    ) -> Capability:
        """Build a Capability by auto-detecting contracts from a trained model.

        Supports:
        - sklearn/xgboost/lightgbm models with auto-schema detection
        - Pydantic models via input_model/output_model for custom schemas
        - Callable backends that process dict -> dict
        """

        schema_bundle = cls._schema_from_runtime_model(
            model,
            feature_names=feature_names,
            field_descriptions=field_descriptions or {},
        )

        # Build input contract (use provided Pydantic model if given)
        if input_model is not None:
            input_schema = _schema_from_model(input_model)
        else:
            input_schema = schema_bundle["input_schema"]

        # Build output contract (use provided Pydantic model if given)
        if output_model is not None:
            output_schema = _schema_from_model(output_model)
            prediction_type = schema_bundle.get("prediction_type", PredictionType.LABEL)
        else:
            output_schema = schema_bundle["output_schema"]
            prediction_type = schema_bundle["prediction_type"]

        capability = cls.model_validate(
            {
                "id": capability_id,
                "name": name,
                "version": version,
                "purpose": purpose,
                "task_type": schema_bundle["task_type"],
                "modality": Modality.TABULAR,
                "input_schema": input_schema,
                "output_schema": output_schema,
                "when_to_use": when_to_use,
                "when_not_to_use": when_not_to_use,
                "limitations": limitations,
                "owner": owner,
                "tags": tags,
                "output_prediction_type": prediction_type,
            }
        )
        backend = resolve_backend(model, feature_order=schema_bundle["feature_order"])
        return capability.attach_backend(backend)

    @staticmethod
    def _schema_from_runtime_model(
        model: Any,
        *,
        feature_names: list[str] | None,
        field_descriptions: dict[str, str],
    ) -> dict[str, Any]:
        """Infer input/output schemas from a trained model object."""
        return infer_schema_bundle(
            model,
            feature_names=feature_names,
            field_descriptions=field_descriptions,
        )

    @model_validator(mode="before")
    @classmethod
    def _from_flat(cls, data: Any) -> Any:
        """Accept flat args and auto-construct nested objects."""
        if isinstance(data, dict):
            data = dict(data)
            if "identity" not in data and "id" in data:
                data["identity"] = Identity(
                    id=data["id"],
                    name=data.get("name")
                    or data["id"].replace("-", " ").replace("_", " ").title(),
                    version=data.get("version", "1.0.0"),
                    task_type=data.get("task_type", TaskType.BINARY_CLASSIFICATION),
                    modality=data.get("modality", Modality.TABULAR),
                    tags=data.get("tags", ()),
                )
            if "intent" not in data and "purpose" in data:
                data["intent"] = IntentOfUse(
                    purpose=data["purpose"],
                    when_to_use=data.get("when_to_use", ()),
                    when_not_to_use=data.get("when_not_to_use", ()),
                    limitations=data.get("limitations", ()),
                )
            if "input_contract" not in data and "input_model" in data:
                schema = _schema_from_model(data["input_model"])
                data["input_contract"] = InputContract(
                    json_schema=schema,
                    field_descriptions=_field_descriptions_from_schema(schema),
                )
            if "input_contract" not in data and "input_schema" in data:
                schema = data["input_schema"]
                data["input_contract"] = InputContract(
                    json_schema=schema,
                    field_descriptions=_field_descriptions_from_schema(schema),
                )
            prediction_type = data.get("output_prediction_type", PredictionType.LABEL)
            if "output_contract" not in data and "output_model" in data:
                schema = _schema_from_model(data["output_model"])
                data["output_contract"] = OutputContract(
                    prediction_type=prediction_type,
                    json_schema=schema,
                )
            if "output_contract" not in data and "output_schema" in data:
                data["output_contract"] = OutputContract(
                    prediction_type=prediction_type,
                    json_schema=data["output_schema"],
                )
            if "governance" not in data:
                data["governance"] = GovernancePolicy(
                    owner=data.get("owner", "unknown"),
                )
        return data

    def summary_for_agent(self) -> dict[str, Any]:
        """Build a compact summary optimized for agent tool selection."""

        return {
            "id": self.identity.id,
            "name": self.identity.name,
            "version": self.identity.version,
            "task_type": self.identity.task_type,
            "modality": self.identity.modality,
            "purpose": self.intent.purpose,
            "when_to_use": list(self.intent.when_to_use),
            "when_not_to_use": list(self.intent.when_not_to_use),
            "limitations": list(self.intent.limitations),
            "input_required_fields": [
                f.name for f in self.input_contract.field_descriptions if f.required
            ],
            "output_type": self.output_contract.prediction_type,
            "deprecated": self.governance.deprecated,
            "tags": list(self.identity.tags),
        }

    def attach_backend(self, backend: ModelBackend) -> Capability:
        """Attach a runtime backend to make this capability directly invokable."""

        self._backend = backend
        self._input_validator = SchemaValidator(
            self.input_contract, validator_type="input"
        )
        self._output_validator = SchemaValidator(
            self.output_contract, validator_type="output"
        )
        self._logger = logger.bind(capability_id=self.identity.id)
        return self

    @property
    def backend(self) -> ModelBackend | None:
        return self._backend

    @property
    def input_validator(self) -> SchemaValidator:
        self._ensure_runtime_components()
        if self._input_validator is None:
            raise RuntimeError("Input validator could not be initialized")
        return self._input_validator

    @property
    def output_validator(self) -> SchemaValidator:
        self._ensure_runtime_components()
        if self._output_validator is None:
            raise RuntimeError("Output validator could not be initialized")
        return self._output_validator

    def _ensure_runtime_components(self) -> None:
        if self._input_validator is None:
            self._input_validator = SchemaValidator(
                self.input_contract, validator_type="input"
            )
        if self._output_validator is None:
            self._output_validator = SchemaValidator(
                self.output_contract, validator_type="output"
            )

    def validate_input(self, payload: dict[str, Any]) -> ValidationResult:
        return self.input_validator.validate(payload)

    def validate_output(self, payload: dict[str, Any]) -> ValidationResult:
        return self.output_validator.validate(payload)

    def _require_backend(self) -> ModelBackend:
        if self._backend is None:
            raise RuntimeError(
                "No backend attached to capability. "
                "Use Capability.from_model(...) or call capability.attach_backend(...)."
            )
        return self._backend

    def _enforce_rate_limit(self) -> None:
        policy = self.execution.rate_limit
        if policy is None or policy.max_requests == 0:
            return
        with self._rate_limit_lock:
            now = time.monotonic()
            window_start = now - policy.per_seconds
            while self._request_times and self._request_times[0] < window_start:
                self._request_times.popleft()
            if len(self._request_times) >= policy.max_requests:
                raise RuntimeError("Rate limit exceeded for capability invocation")
            self._request_times.append(now)

    def _validate_input_or_raise(self, payload: dict[str, Any]) -> None:
        result = self.validate_input(payload)
        if not result.valid:
            raise CapabilityValidationError(result)

    def _validate_output_or_raise(self, payload: dict[str, Any]) -> None:
        result = self.validate_output(payload)
        if not result.valid:
            raise CapabilityValidationError(result)

    def _apply_retry_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        backend = self._require_backend()
        retry = self.execution.retry
        for attempt in range(1, retry.max_attempts + 1):
            try:
                return backend.predict(payload)
            except (KeyboardInterrupt, SystemExit, CapabilityValidationError):
                raise
            except Exception:
                if attempt >= retry.max_attempts:
                    raise
                if retry.backoff_seconds > 0:
                    time.sleep(retry.backoff_seconds)
        raise RuntimeError("Retry loop exited unexpectedly")

    async def _apply_retry_async(self, payload: dict[str, Any]) -> dict[str, Any]:
        backend = self._require_backend()
        retry = self.execution.retry
        for attempt in range(1, retry.max_attempts + 1):
            try:
                return await backend.predict_async(payload)
            except (KeyboardInterrupt, SystemExit, CapabilityValidationError):
                raise
            except Exception:
                if attempt >= retry.max_attempts:
                    raise
                if retry.backoff_seconds > 0:
                    await asyncio.sleep(retry.backoff_seconds)
        raise RuntimeError("Retry loop exited unexpectedly")

    def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._validate_input_or_raise(payload)
        self._enforce_rate_limit()
        timeout = self.execution.timeout_seconds
        future = _SHARED_EXECUTOR.submit(self._apply_retry_sync, payload)
        try:
            output = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError(f"Invocation timed out after {timeout} seconds") from exc

        self._validate_output_or_raise(output)
        self._logger.info("capability invocation completed")
        return output

    async def invoke_async(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._validate_input_or_raise(payload)
        self._enforce_rate_limit()
        timeout = self.execution.timeout_seconds
        output = await asyncio.wait_for(self._apply_retry_async(payload), timeout)
        self._validate_output_or_raise(output)
        return output

    def invoke_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        backend = self._require_backend()
        for payload in payloads:
            self._validate_input_or_raise(payload)
            self._enforce_rate_limit()
        output_batch = backend.predict_batch(payloads)
        for output in output_batch:
            self._validate_output_or_raise(output)
        return output_batch

    async def invoke_batch_async(
        self, payloads: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        backend = self._require_backend()
        for payload in payloads:
            self._validate_input_or_raise(payload)
            self._enforce_rate_limit()
        output_batch = await backend.predict_batch_async(payloads)
        for output in output_batch:
            self._validate_output_or_raise(output)
        return output_batch
