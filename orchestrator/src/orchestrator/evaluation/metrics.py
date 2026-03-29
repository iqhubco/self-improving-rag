"""Evaluation metrics aggregation for RAG experiments.

Provides the Metrics dataclass and extract_metrics function for
computing mean scores from Arize experiment DataFrames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Metrics:
    """Aggregated evaluation metrics across all examples."""

    hallucination_rate: float = 0.0
    faithfulness: float = 0.0
    recall_at_1: float = 0.0
    recall_at_5: float = 0.0
    answer_relevance: float = 0.0
    context_relevance: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Serialize metrics to dict."""
        return {
            "hallucination_rate": self.hallucination_rate,
            "faithfulness": self.faithfulness,
            "recall_at_1": self.recall_at_1,
            "recall_at_5": self.recall_at_5,
            "answer_relevance": self.answer_relevance,
            "context_relevance": self.context_relevance,
        }


# Mapping from evaluator function names to Metrics field names.
EVALUATOR_COLUMN_MAP: dict[str, str] = {
    "hallucination_evaluator": "hallucination_rate",
    "faithfulness_evaluator": "faithfulness",
    "recall_at_1_evaluator": "recall_at_1",
    "recall_at_5_evaluator": "recall_at_5",
    "answer_relevance_evaluator": "answer_relevance",
    "context_relevance_evaluator": "context_relevance",
}


def extract_metrics(experiment_df: Any) -> Metrics:
    """Extract aggregated metrics from an Arize experiment DataFrame.

    Args:
        experiment_df: DataFrame returned by ArizeClient.experiments.run().

    Returns:
        Aggregated Metrics across all examples.
    """
    metrics = Metrics()
    for col_prefix, metric_name in EVALUATOR_COLUMN_MAP.items():
        score_col = f"eval.{col_prefix}.score"
        if score_col in experiment_df.columns:
            mean_score = float(experiment_df[score_col].mean())
            setattr(metrics, metric_name, mean_score)
    return metrics
