"""Improvement diagnoser for RAG experiment failure analysis.

Classifies the primary failure mode from evaluation results by sending
metrics, configs, failure cases, and iteration history to Claude Sonnet.
"""

from __future__ import annotations

import enum
import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from orchestrator.evaluation.metrics import Metrics
from orchestrator.evaluation.runner import FailureCase

logger = logging.getLogger(__name__)


class FailureMode(enum.Enum):
    """Classification of the primary failure mode in a RAG pipeline."""

    RETRIEVAL_MISS = "retrieval_miss"
    RANKING_MISS = "ranking_miss"
    CHUNKING_PROBLEM = "chunking_problem"
    GENERATION_ERROR = "generation_error"
    QUERY_MISMATCH = "query_mismatch"
    MIXED = "mixed"


@dataclass
class Diagnosis:
    """Result of diagnosing RAG pipeline failures.

    Attributes:
        failure_mode: The classified primary failure mode.
        evidence: Human-readable explanation of the diagnosis.
        confidence: Confidence score between 0.0 and 1.0.
    """

    failure_mode: FailureMode
    evidence: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnosis to a JSON-compatible dictionary."""
        return {
            "failure_mode": self.failure_mode.value,
            "evidence": self.evidence,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Diagnosis:
        """Deserialize diagnosis from a dictionary."""
        return cls(
            failure_mode=FailureMode(data["failure_mode"]),
            evidence=str(data["evidence"]),
            confidence=float(data["confidence"]),
        )


_DIAGNOSIS_SYSTEM_PROMPT = """\
You are an expert RAG pipeline diagnostician. Your job is to analyze evaluation \
metrics, failure cases, and iteration history to classify the PRIMARY failure mode \
of a retrieval-augmented generation system.

## Failure Mode Taxonomy

| Failure Mode | Description | Key Signals |
|---|---|---|
| retrieval_miss | Relevant documents not retrieved at all | Low Recall@1/5, high context_relevance but low faithfulness |
| ranking_miss | Relevant docs retrieved but ranked too low | Low Recall@1 but decent Recall@5, reranking may help |
| chunking_problem | Chunks too large/small or split poorly | High Recall@5 but low context_relevance, relevant info split across chunks |
| generation_error | LLM produces poor answers despite good context | High context_relevance + faithfulness concerns, hallucination issues |
| query_mismatch | User query doesn't match indexed terminology | Low recall across the board, query transformation may help |
| mixed | Multiple failure modes with no clear primary | Metrics degraded across multiple dimensions equally |

## Diagnosis-to-Action Mapping

| Failure Mode | Recommended Actions |
|---|---|
| retrieval_miss | Increase retrieval_k, switch to hybrid search, add embeddings enrichment |
| ranking_miss | Enable reranker, increase retrieval_k, tune hybrid_alpha |
| chunking_problem | Adjust chunk_size/overlap, change split_strategy, enable title prefix |
| generation_error | Switch LLM model, change system_prompt, enable self_check, lower temperature |
| query_mismatch | Enable query_rewrite, enable hyde, add hypothetical_questions enrichment |
| mixed | Make conservative changes addressing the worst metric first |

## Response Format

Respond with a JSON object containing exactly these fields:
- "failure_mode": one of "retrieval_miss", "ranking_miss", "chunking_problem", \
"generation_error", "query_mismatch", "mixed"
- "evidence": a concise explanation (2-4 sentences) citing specific metrics and \
failure patterns that support the diagnosis
- "confidence": a float between 0.0 and 1.0 indicating confidence in the diagnosis

Respond ONLY with valid JSON, no additional text."""

_DIAGNOSIS_USER_TEMPLATE = """\
## Current Configuration

### Index Pipeline Config
{index_config}

### Agent Config
{agent_config}

## Current Metrics (Iteration {iteration_number})
{metrics}

## Sample Failure Cases ({failure_count} total, showing up to 5)
{failures}

## Iteration History
{history}

Analyze the above and classify the primary failure mode."""


def _call_claude(
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    """Call Claude Sonnet via the Anthropic Messages API.

    Args:
        system_prompt: System-level instructions.
        user_prompt: User message content.

    Returns:
        Parsed JSON response from the model.

    Raises:
        urllib.error.URLError: If the API call fails.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    payload = json.dumps(
        {
            "model": "claude-sonnet-4-6-20250514",
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(req, timeout=90.0) as resp:
        data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    content = data["content"][0]["text"]
    # Strip markdown code fences if present
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    result: dict[str, Any] = json.loads(text)
    return result


def _format_failures(failures: list[FailureCase], max_shown: int = 5) -> str:
    """Format failure cases for the diagnosis prompt.

    Args:
        failures: List of failure cases from evaluation.
        max_shown: Maximum number of failures to include.

    Returns:
        Formatted string of failure cases.
    """
    if not failures:
        return "No failure cases."
    lines: list[str] = []
    for fc in failures[:max_shown]:
        lines.append(f"### Example: {fc.example_id}")
        lines.append(f"**Question:** {fc.question}")
        lines.append(f"**Expected:** {fc.reference}")
        lines.append(f"**Got:** {fc.answer}")
        lines.append(f"**Scores:** {json.dumps(fc.scores)}")
        explanations = {k: v for k, v in fc.explanations.items() if v}
        if explanations:
            lines.append(f"**Evaluator explanations:** {json.dumps(explanations)}")
        lines.append("")
    return "\n".join(lines)


def _format_history(
    history: list[dict[str, Any]],
) -> str:
    """Format iteration history for the diagnosis prompt.

    Args:
        history: List of dicts with iteration_number, metrics, improvement_plan.

    Returns:
        Formatted string of iteration history.
    """
    if not history:
        return "No prior iterations (this is the baseline)."
    lines: list[str] = []
    for entry in history:
        iteration_num = entry.get("iteration_number", "?")
        metrics = entry.get("metrics", {})
        plan = entry.get("improvement_plan", {})
        lines.append(f"### Iteration {iteration_num}")
        lines.append(f"**Metrics:** {json.dumps(metrics)}")
        if plan:
            lines.append(f"**Improvement plan:** {json.dumps(plan)}")
        lines.append("")
    return "\n".join(lines)


def diagnose(
    index_config: dict[str, Any],
    agent_config: dict[str, Any],
    metrics: Metrics,
    failures: list[FailureCase],
    history: list[dict[str, Any]],
    iteration_number: int = 1,
) -> Diagnosis:
    """Diagnose the primary failure mode of the RAG pipeline.

    Sends current configs, metrics, sample failure cases with Arize
    evaluator explanations, and iteration history to Claude Sonnet
    for classification.

    Args:
        index_config: Current IndexPipelineConfig as dict.
        agent_config: Current AgentConfig as dict.
        metrics: Current iteration's aggregated metrics.
        failures: List of failure cases from evaluation.
        history: List of dicts with prior iterations' metrics and plans.
        iteration_number: Current iteration number.

    Returns:
        Diagnosis with classified failure mode, evidence, and confidence.
    """
    user_prompt = _DIAGNOSIS_USER_TEMPLATE.format(
        index_config=json.dumps(index_config, indent=2),
        agent_config=json.dumps(agent_config, indent=2),
        metrics=json.dumps(metrics.to_dict(), indent=2),
        iteration_number=iteration_number,
        failure_count=len(failures),
        failures=_format_failures(failures),
        history=_format_history(history),
    )

    logger.info("Sending diagnosis request to Claude Sonnet")
    try:
        result = _call_claude(_DIAGNOSIS_SYSTEM_PROMPT, user_prompt)
    except (urllib.error.URLError, json.JSONDecodeError, KeyError) as exc:
        logger.error("Diagnosis LLM call failed: %s", exc)
        return Diagnosis(
            failure_mode=FailureMode.MIXED,
            evidence=f"Diagnosis failed due to LLM error: {exc}",
            confidence=0.0,
        )

    failure_mode_str = result.get("failure_mode", "mixed")
    try:
        failure_mode = FailureMode(failure_mode_str)
    except ValueError:
        logger.warning(
            "Unknown failure mode '%s', defaulting to mixed", failure_mode_str
        )
        failure_mode = FailureMode.MIXED

    confidence = max(0.0, min(1.0, float(result.get("confidence", 0.5))))

    diagnosis = Diagnosis(
        failure_mode=failure_mode,
        evidence=str(result.get("evidence", "")),
        confidence=confidence,
    )
    logger.info(
        "Diagnosis: %s (confidence=%.2f)",
        diagnosis.failure_mode.value,
        diagnosis.confidence,
    )
    return diagnosis
