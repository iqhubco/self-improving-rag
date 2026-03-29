"""SQLAlchemy ORM models for experiments, iterations, and metrics."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all ORM models."""


def _uuid() -> str:
    """Generate a new UUID4 string."""
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(timezone.utc)


class Experiment(Base):
    """An experiment record tracking a self-improving RAG run."""

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="pending")
    domain_hint: Mapped[str] = mapped_column(
        String(100), nullable=False, default="general"
    )
    corpus_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    max_iterations: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    qa_pairs: Mapped[str | None] = mapped_column(Text, nullable=True)
    dataset_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    iterations: Mapped[list["Iteration"]] = relationship(
        "Iteration", back_populates="experiment", cascade="all, delete-orphan"
    )


class Iteration(Base):
    """A single iteration within an experiment."""

    __tablename__ = "iterations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    experiment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("experiments.id"), nullable=False
    )
    iteration_number: Mapped[int] = mapped_column(Integer, nullable=False)
    index_pipeline_config: Mapped[str | None] = mapped_column(Text, nullable=True)
    agent_config: Mapped[str | None] = mapped_column(Text, nullable=True)
    improvement_plan: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    experiment: Mapped["Experiment"] = relationship(
        "Experiment", back_populates="iterations"
    )
    metrics: Mapped[list["Metric"]] = relationship(
        "Metric", back_populates="iteration", cascade="all, delete-orphan"
    )


class Metric(Base):
    """Evaluation metrics for a single iteration."""

    __tablename__ = "metrics"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    iteration_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("iterations.id"), nullable=False
    )
    hallucination_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall_at_1: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall_at_5: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_relevance: Mapped[float | None] = mapped_column(Float, nullable=True)
    context_relevance: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_results: Mapped[str | None] = mapped_column(Text, nullable=True)

    iteration: Mapped["Iteration"] = relationship("Iteration", back_populates="metrics")
