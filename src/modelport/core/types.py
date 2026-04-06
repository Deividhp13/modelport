"""Type aliases used internally by modelport."""

from __future__ import annotations

from enum import StrEnum


class TaskType(StrEnum):
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"
    RANKING = "ranking"
    EMBEDDING = "embedding"
    GENERATION = "generation"


class Modality(StrEnum):
    TABULAR = "tabular"
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    MULTIMODAL = "multimodal"


class PredictionType(StrEnum):
    LABEL = "label"
    SCORE = "score"
    PROBABILITIES = "probabilities"
    EMBEDDING_VECTOR = "embedding_vector"
    TEXT = "text"
