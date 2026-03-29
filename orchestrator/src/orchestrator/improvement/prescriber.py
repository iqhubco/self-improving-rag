"""Improvement prescriber for RAG experiment config changes.

Produces concrete config change plans from a diagnosis by sending
the diagnosis, current configs, and iteration history to Claude Sonnet.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from orchestrator.improvement.diagnoser import Diagnosis

logger = logging.getLogger(__name__)


@dataclass
class ConfigChange:
    """A single configuration parameter change.

    Attributes:
        target: Which config to change ('index_pipeline' or 'agent').
        parameter: The parameter name to change.
        old_value: The current value.
        new_value: The proposed new value.
        rationale: Why this change is recommended.
    """

    target: str
    parameter: str
    old_value: Any
    new_value: Any
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "target": self.target,
            "parameter": self.parameter,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConfigChange:
        """Deserialize from a dictionary."""
        return cls(
            target=str(data["target"]),
            parameter=str(data["parameter"]),
            old_value=data["old_value"],
            new_value=data["new_value"],
            rationale=str(data["rationale"]),
        )


@dataclass
class ImprovementPlan:
    """A plan of up to 3 config changes to improve the RAG pipeline.

    Attributes:
        changes: List of ConfigChange objects (max 3).
        summary: Brief summary of the improvement strategy.
    """

    changes: list[ConfigChange]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "changes": [c.to_dict() for c in self.changes],
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImprovementPlan:
        """Deserialize from a dictionary."""
        return cls(
            changes=[ConfigChange.from_dict(c) for c in data.get("changes", [])],
            summary=str(data.get("summary", "")),
        )


_PRESCRIBER_SYSTEM_PROMPT = """\
You are an expert RAG pipeline optimizer. Given a diagnosis of the primary \
failure mode, current configurations, and iteration history, you must produce \
a concrete improvement plan with specific config changes.

## Rules

1. **Max 3 changes per iteration** — focus on the highest-impact changes.
2. **No rollback of gains** — never revert a change that improved metrics in \
a prior iteration. Check the history carefully.
3. **One thing at a time** — prefer changing related parameters together \
(e.g., enabling reranker + setting reranker_top_k) but avoid mixing unrelated \
changes.
4. **Valid targets** — each change targets either "index_pipeline" or "agent".

## Valid Parameters

### index_pipeline
- chunk_size (int): 128–2048
- chunk_overlap (int): 0–512
- split_strategy (str): "fixed", "recursive", "semantic", "heading-based"
- add_title_prefix (bool)
- add_summary (bool)
- add_keywords (bool)
- add_hypothetical_questions (bool)
- embedding_model (str): "text-embedding-3-small", "text-embedding-3-large"
- embed_fields (list[str]): subset of ["text", "summary", "hypothetical_questions"]
- similarity_metric (str): "cosine", "l2", "dot_product"

### agent
- query_rewrite (bool)
- query_decompose (bool)
- hyde (bool)
- retrieval_k (int): 1–20
- search_type (str): "vector", "keyword", "hybrid"
- hybrid_alpha (float): 0.0–1.0
- use_reranker (bool)
- reranker_model (str): "cross-encoder/ms-marco-MiniLM-L-6-v2"
- reranker_top_k (int): 1–10
- llm_model (str): "gpt-4o-mini", "gpt-4o", "gpt-5.4-mini", "gpt-5.4", \
"claude-sonnet-4-6", "claude-haiku-4-5"
- temperature (float): 0.0–1.0
- system_prompt (str): "default", "citation_focused", "concise", \
"legal_specialist", "step_by_step", "strict_context_only"
- max_context_tokens (int): 1000–16000
- citation_mode (bool)
- self_check (bool)

## Diagnosis-to-Action Mapping

| Failure Mode | Recommended Actions |
|---|---|
| retrieval_miss | Increase retrieval_k, switch to hybrid search, enable enrichments, \
upgrade embedding model |
| ranking_miss | Enable reranker, increase retrieval_k, tune hybrid_alpha |
| chunking_problem | Adjust chunk_size/overlap, change split_strategy, enable \
title prefix |
| generation_error | Switch llm_model, change system_prompt, enable self_check, \
lower temperature |
| query_mismatch | Enable query_rewrite, enable hyde, add \
hypothetical_questions enrichment |
| mixed | Address the worst metric first with conservative changes |

## Response Format

Respond with a JSON object:
{
  "changes": [
    {
      "target": "index_pipeline" or "agent",
      "parameter": "param_name",
      "old_value": <current value>,
      "new_value": <proposed value>,
      "rationale": "Why this change helps"
    }
  ],
  "summary": "Brief description of the improvement strategy"
}

Respond ONLY with valid JSON, no additional text."""

_PRESCRIBER_USER_TEMPLATE = """\
## Diagnosis
- **Failure mode:** {failure_mode}
- **Evidence:** {evidence}
- **Confidence:** {confidence}

## Current Index Pipeline Config
{index_config}

## Current Agent Config
{agent_config}

## Iteration History
{history}

Produce an improvement plan with up to 3 concrete config changes. \
Do NOT revert any change that showed metric improvement in the history."""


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
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    result: dict[str, Any] = json.loads(text)
    return result


def _format_history(history: list[dict[str, Any]]) -> str:
    """Format iteration history for the prescriber prompt.

    Args:
        history: List of dicts with iteration_number, metrics,
            improvement_plan, and config snapshots.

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
            lines.append(f"**Changes applied:** {json.dumps(plan)}")
        lines.append("")
    return "\n".join(lines)


def _find_beneficial_changes(
    history: list[dict[str, Any]],
) -> set[tuple[str, str]]:
    """Identify (target, parameter) pairs that showed metric gains.

    Looks at consecutive iterations in history. If metrics improved after
    a change was applied, that change is considered beneficial.

    Args:
        history: List of iteration dicts with metrics and improvement_plan.

    Returns:
        Set of (target, parameter) tuples that should not be reverted.
    """
    beneficial: set[tuple[str, str]] = set()
    sorted_history = sorted(history, key=lambda h: h.get("iteration_number", 0))
    for i in range(1, len(sorted_history)):
        prev_metrics = sorted_history[i - 1].get("metrics", {})
        curr_metrics = sorted_history[i].get("metrics", {})
        plan = sorted_history[i].get("improvement_plan", {})
        changes = plan.get("changes", []) if isinstance(plan, dict) else []

        # Check if overall metrics improved
        improved = False
        for key in (
            "recall_at_1",
            "recall_at_5",
            "faithfulness",
            "answer_relevance",
            "context_relevance",
        ):
            prev_val = prev_metrics.get(key, 0.0)
            curr_val = curr_metrics.get(key, 0.0)
            if isinstance(prev_val, (int, float)) and isinstance(
                curr_val, (int, float)
            ):
                if curr_val > prev_val:
                    improved = True
                    break

        # Hallucination: lower is better
        prev_hall = prev_metrics.get("hallucination_rate", 1.0)
        curr_hall = curr_metrics.get("hallucination_rate", 1.0)
        if isinstance(prev_hall, (int, float)) and isinstance(curr_hall, (int, float)):
            if curr_hall < prev_hall:
                improved = True

        if improved:
            for change in changes:
                if isinstance(change, dict):
                    target = change.get("target", "")
                    param = change.get("parameter", "")
                    if target and param:
                        beneficial.add((target, param))

    return beneficial


def prescribe(
    diagnosis: Diagnosis,
    current_index_config: dict[str, Any],
    current_agent_config: dict[str, Any],
    history: list[dict[str, Any]],
) -> ImprovementPlan:
    """Produce a concrete config change plan from a diagnosis.

    Sends the diagnosis, current configs, and iteration history to
    Claude Sonnet to generate up to 3 config changes.

    Args:
        diagnosis: The classified failure mode and evidence.
        current_index_config: Current IndexPipelineConfig as dict.
        current_agent_config: Current AgentConfig as dict.
        history: List of dicts with prior iterations' metrics and plans.

    Returns:
        ImprovementPlan with up to 3 ConfigChange objects.
    """
    user_prompt = _PRESCRIBER_USER_TEMPLATE.format(
        failure_mode=diagnosis.failure_mode.value,
        evidence=diagnosis.evidence,
        confidence=diagnosis.confidence,
        index_config=json.dumps(current_index_config, indent=2),
        agent_config=json.dumps(current_agent_config, indent=2),
        history=_format_history(history),
    )

    logger.info("Sending prescription request to Claude Sonnet")
    try:
        result = _call_claude(_PRESCRIBER_SYSTEM_PROMPT, user_prompt)
    except (urllib.error.URLError, json.JSONDecodeError, KeyError) as exc:
        logger.error("Prescriber LLM call failed: %s", exc)
        return ImprovementPlan(
            changes=[],
            summary=f"Prescription failed due to LLM error: {exc}",
        )

    raw_changes = result.get("changes", [])
    if not isinstance(raw_changes, list):
        raw_changes = []

    # Enforce max 3 changes
    raw_changes = raw_changes[:3]

    # Filter out rollbacks of beneficial changes
    beneficial = _find_beneficial_changes(history)
    changes: list[ConfigChange] = []
    for raw in raw_changes:
        if not isinstance(raw, dict):
            continue
        target = str(raw.get("target", ""))
        parameter = str(raw.get("parameter", ""))

        # Determine old value from current config
        if target == "index_pipeline":
            old_value = current_index_config.get(parameter, raw.get("old_value"))
        elif target == "agent":
            old_value = current_agent_config.get(parameter, raw.get("old_value"))
        else:
            continue

        new_value = raw.get("new_value")

        # Skip if this would revert a beneficial change
        if (target, parameter) in beneficial and new_value == old_value:
            logger.info(
                "Skipping revert of beneficial change: %s.%s", target, parameter
            )
            continue

        changes.append(
            ConfigChange(
                target=target,
                parameter=parameter,
                old_value=old_value,
                new_value=new_value,
                rationale=str(raw.get("rationale", "")),
            )
        )

    summary = str(result.get("summary", ""))
    plan = ImprovementPlan(changes=changes, summary=summary)
    logger.info(
        "Improvement plan: %d changes — %s",
        len(plan.changes),
        plan.summary,
    )
    return plan


def apply_improvements(
    index_config: dict[str, Any],
    agent_config: dict[str, Any],
    plan: ImprovementPlan,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply an improvement plan to produce updated configs.

    Args:
        index_config: Current IndexPipelineConfig as dict.
        agent_config: Current AgentConfig as dict.
        plan: The improvement plan with config changes.

    Returns:
        Tuple of (new_index_config, new_agent_config) dicts.
    """
    new_index = dict(index_config)
    new_agent = dict(agent_config)

    for change in plan.changes:
        if change.target == "index_pipeline":
            new_index[change.parameter] = change.new_value
            logger.info(
                "Applied index_pipeline.%s: %s -> %s",
                change.parameter,
                change.old_value,
                change.new_value,
            )
        elif change.target == "agent":
            new_agent[change.parameter] = change.new_value
            logger.info(
                "Applied agent.%s: %s -> %s",
                change.parameter,
                change.old_value,
                change.new_value,
            )
        else:
            logger.warning("Unknown target '%s', skipping", change.target)

    return new_index, new_agent
