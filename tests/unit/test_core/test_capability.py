import pytest
from pydantic import BaseModel, Field, ValidationError
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from modelport.core.capability import Capability


def test_capability_is_frozen(sample_capability) -> None:
    with pytest.raises((TypeError, ValidationError)):
        sample_capability.identity.id = "new-id"


def test_summary_for_agent(sample_capability) -> None:
    summary = sample_capability.summary_for_agent()
    assert summary["id"] == "fraud-detector"
    assert "amount" in summary["input_required_fields"]


def test_capability_flat_api() -> None:
    cap = Capability(
        id="churn-predictor",
        purpose="Predict customer churn",
        input_schema={
            "type": "object",
            "properties": {
                "tenure": {"type": "number", "description": "Months as customer"},
                "monthly_charges": {"type": "number"},
            },
            "required": ["tenure", "monthly_charges"],
        },
        output_schema={
            "type": "object",
            "properties": {"prediction": {"type": "number"}},
        },
        when_to_use=("Estimating churn for existing customers",),
        when_not_to_use=("New customers with no history",),
        limitations=("Only trained on 2023 data",),
        owner="data-team",
    )

    assert cap.identity.id == "churn-predictor"
    assert cap.identity.name == "Churn Predictor"
    assert cap.identity.version == "1.0.0"
    assert cap.intent.purpose == "Predict customer churn"
    assert len(cap.intent.when_to_use) == 1
    assert len(cap.intent.when_not_to_use) == 1
    assert len(cap.intent.limitations) == 1
    assert cap.input_contract.json_schema["type"] == "object"
    assert len(cap.input_contract.field_descriptions) == 2
    assert cap.input_contract.field_descriptions[0].required is True
    assert cap.output_contract.json_schema["type"] == "object"
    assert cap.governance.owner == "data-team"


def test_capability_flat_api_defaults() -> None:
    cap = Capability(
        id="x",
        purpose="y",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
    )

    assert cap.identity.version == "1.0.0"
    assert cap.governance.owner == "unknown"
    assert len(cap.intent.when_to_use) == 0
    assert len(cap.intent.limitations) == 0


def test_capability_flat_api_name_derived() -> None:
    cap = Capability(
        id="my-model",
        purpose="test",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
    )
    assert cap.identity.name == "My Model"


def test_capability_with_pydantic_models() -> None:
    class CustomerProfile(BaseModel):
        tenure: float = Field(description="Months as customer")
        monthly_charges: float = Field(description="Monthly bill amount")

    class ChurnPrediction(BaseModel):
        prediction: float = Field(description="Churn probability")
        confidence: float = Field(description="Model confidence")

    cap = Capability(
        id="churn-predictor",
        purpose="Predict customer churn",
        input_model=CustomerProfile,
        output_model=ChurnPrediction,
    )

    assert cap.input_contract.json_schema["type"] == "object"
    assert "tenure" in cap.input_contract.json_schema["properties"]
    assert cap.input_contract.field_descriptions[0].description
    assert cap.output_contract.json_schema["type"] == "object"


@pytest.mark.slow
def test_capability_from_model_sklearn() -> None:
    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target
    model = LogisticRegression(max_iter=200).fit(x, y)

    cap = Capability.from_model(
        model,
        capability_id="iris-classifier",
        purpose="Predict iris species",
    )

    assert cap.identity.id == "iris-classifier"
    assert cap.identity.task_type.value == "multiclass_classification"
    assert "sepal_length_cm" in cap.input_contract.json_schema["properties"]
    assert "prediction" in cap.output_contract.json_schema["properties"]


@pytest.mark.slow
def test_capability_from_model_with_generated_feature_names() -> None:
    iris = load_iris()
    x = iris.data
    y = iris.target
    model = LogisticRegression(max_iter=200).fit(x, y)

    cap = Capability.from_model(
        model,
        capability_id="iris-classifier",
        purpose="Predict iris species",
    )

    assert "feature_0" in cap.input_contract.json_schema["properties"]
