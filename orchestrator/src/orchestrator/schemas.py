"""Pydantic response schemas for the orchestrator API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MetricsResponse(BaseModel):
    """Evaluation metrics for a single iteration."""

    hallucination_rate: float = Field(alias="hallucinationRate", default=0.0)
    faithfulness: float = 0.0
    recall_at_1: float = Field(alias="recallAt1", default=0.0)
    recall_at_5: float = Field(alias="recallAt5", default=0.0)
    answer_relevance: float = Field(alias="answerRelevance", default=0.0)
    context_relevance: float = Field(alias="contextRelevance", default=0.0)

    model_config = {"populate_by_name": True}


class ConfigChangeResponse(BaseModel):
    """A single config parameter change."""

    parameter: str
    old_value: str = Field(alias="oldValue")
    new_value: str = Field(alias="newValue")

    model_config = {"populate_by_name": True}


class IterationResponse(BaseModel):
    """A single iteration within an experiment."""

    number: int
    summary: str
    diagnosis: str | None = None
    config_diff: list[ConfigChangeResponse] = Field(alias="configDiff", default=[])
    metrics: MetricsResponse
    duration: str
    index_pipeline_config: dict[str, object] = Field(
        alias="indexPipelineConfig", default={}
    )
    agent_config: dict[str, object] = Field(alias="agentConfig", default={})

    model_config = {"populate_by_name": True}


class ExperimentResponse(BaseModel):
    """Full experiment response with iterations and metrics."""

    id: str
    name: str
    domain: str
    status: str
    current_iteration: int = Field(alias="currentIteration")
    iterations: list[IterationResponse] = []
    created_at: str = Field(alias="createdAt")
    completed_at: str | None = Field(alias="completedAt", default=None)

    model_config = {"populate_by_name": True}


class ExperimentListResponse(BaseModel):
    """Experiment summary for list view."""

    id: str
    name: str
    domain: str
    status: str
    current_iteration: int = Field(alias="currentIteration")
    iterations: list[IterationResponse] = []
    created_at: str = Field(alias="createdAt")
    completed_at: str | None = Field(alias="completedAt", default=None)

    model_config = {"populate_by_name": True}
