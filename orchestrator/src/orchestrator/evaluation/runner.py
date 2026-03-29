"""Evaluation runner using Arize AX experiments.

Invokes the LangGraph agent against a test dataset and collects results
via the Arize experiment framework.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from arize import ArizeClient

from orchestrator.evaluation.evaluators import (
    ALL_EVALUATORS,
    _extract_answer,
)
from orchestrator.evaluation.metrics import Metrics, extract_metrics

logger = logging.getLogger(__name__)


@dataclass
class FailureCase:
    """A single evaluation failure case with details."""

    example_id: str
    question: str
    answer: str
    reference: str
    retrieved_contexts: list[str]
    scores: dict[str, float] = field(default_factory=dict)
    explanations: dict[str, str] = field(default_factory=dict)


def _extract_failures(
    experiment_df: Any,
    threshold: float = 0.5,
) -> list[FailureCase]:
    """Extract failure cases where any evaluator scored below threshold.

    Args:
        experiment_df: DataFrame from Arize experiment run.
        threshold: Score threshold below which a case is considered failing.

    Returns:
        List of FailureCase objects.
    """
    failures: list[FailureCase] = []
    score_cols = [
        c
        for c in experiment_df.columns
        if c.startswith("eval.") and c.endswith(".score")
    ]
    explanation_cols = [
        c
        for c in experiment_df.columns
        if c.startswith("eval.") and c.endswith(".explanation")
    ]

    for _, row in experiment_df.iterrows():
        # Check if any evaluator is below threshold
        any_below = False
        scores: dict[str, float] = {}
        explanations: dict[str, str] = {}
        for col in score_cols:
            val = row.get(col)
            if val is not None:
                evaluator_name = col.replace("eval.", "").replace(".score", "")
                scores[evaluator_name] = float(val)
                if float(val) < threshold:
                    any_below = True
        for col in explanation_cols:
            val = row.get(col)
            if val is not None:
                evaluator_name = col.replace("eval.", "").replace(".explanation", "")
                explanations[evaluator_name] = str(val)

        if not any_below:
            continue

        # Extract output for context
        output = row.get("output", {})
        docs = []
        if isinstance(output, dict):
            docs = output.get("docs", [])
        contexts = []
        for doc in docs:
            if isinstance(doc, dict):
                contexts.append(str(doc.get("page_content", doc.get("text", ""))))

        failures.append(
            FailureCase(
                example_id=str(row.get("example_id", row.get("id", ""))),
                question=str(row.get("input.question", row.get("question", ""))),
                answer=_extract_answer(output),
                reference=str(row.get("input.answer", row.get("answer", ""))),
                retrieved_contexts=contexts,
                scores=scores,
                explanations=explanations,
            )
        )

    return failures


# --- Task function ---


def _make_task(
    agent_config_dict: dict[str, Any],
    alias_name: str,
    embedding_model: str,
) -> Any:
    """Create a task function that invokes the agent graph.

    The returned function matches the Arize experiment task signature:
    fn(dataset_row) -> dict.

    Args:
        agent_config_dict: AgentConfig as dict for graph config.
        alias_name: OpenSearch alias name.
        embedding_model: Embedding model name.

    Returns:
        Task callable for Arize experiments.
    """
    import asyncio
    import sys

    sys.path.insert(
        0,
        str(
            __import__("pathlib").Path(__file__).resolve().parents[4] / "agent" / "src"
        ),
    )

    def task(dataset_row: Any) -> dict[str, Any]:
        """Invoke the agent graph for a single dataset row."""
        from agent.config import AgentConfig  # type: ignore[import-not-found]
        from agent.graph import build_graph  # type: ignore[import-not-found]

        agent_config = AgentConfig.from_dict(agent_config_dict)
        compiled_graph = build_graph(agent_config, alias_name, embedding_model)

        question = dataset_row.get("question", "")
        graph_input = {"messages": [{"role": "user", "content": question}]}
        config = {"configurable": {"agent_config": agent_config}}

        # Run async graph in sync context
        loop: asyncio.AbstractEventLoop
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as pool:
                    result = pool.submit(
                        asyncio.run,
                        compiled_graph.ainvoke(graph_input, config=config),
                    ).result(timeout=120)
            else:
                result = loop.run_until_complete(
                    compiled_graph.ainvoke(graph_input, config=config)
                )
        except RuntimeError:
            result = asyncio.run(compiled_graph.ainvoke(graph_input, config=config))

        # Serialize LangChain objects to dicts for evaluators
        output: dict[str, Any] = {}
        if hasattr(result, "messages"):
            messages = result.messages
        elif isinstance(result, dict):
            messages = result.get("messages", [])
        else:
            messages = []
        output["messages"] = [
            {"role": "assistant", "content": str(getattr(m, "content", m))}
            for m in messages
        ]

        if hasattr(result, "docs"):
            docs = result.docs
        elif isinstance(result, dict):
            docs = result.get("docs", [])
        else:
            docs = []
        output["docs"] = [
            {
                "page_content": str(getattr(d, "page_content", "")),
                "metadata": dict(getattr(d, "metadata", {}))
                if hasattr(d, "metadata")
                else d.get("metadata", {}),
            }
            for d in docs
        ]
        return output

    return task


# --- Main entry point ---


def run_evaluation(
    agent_config: dict[str, Any],
    alias_name: str,
    experiment_name: str,
    dataset_id: str,
    iteration_number: int,
    embedding_model: str = "text-embedding-3-small",
) -> tuple[Metrics, list[FailureCase]]:
    """Run evaluation of the agent against a test dataset via Arize AX.

    Creates an Arize experiment that runs the agent task against each
    dataset row, then applies all evaluators to score the results.

    Args:
        agent_config: AgentConfig as dict.
        alias_name: OpenSearch alias name for retrieval.
        experiment_name: Base experiment name (e.g. 'victorian-bench-book').
        dataset_id: Arize dataset ID to evaluate against.
        iteration_number: Current iteration number for experiment naming.
        embedding_model: Embedding model name for query vectors.

    Returns:
        Tuple of (aggregated Metrics, list of FailureCase objects).
    """
    api_key = os.environ.get("ARIZE_API_KEY", "")
    client = ArizeClient(api_key=api_key, request_verify=False)

    task = _make_task(agent_config, alias_name, embedding_model)
    arize_experiment_name = f"{experiment_name}_iter_{iteration_number}"

    logger.info(
        "Starting Arize experiment '%s' with dataset '%s'",
        arize_experiment_name,
        dataset_id,
    )

    _experiment, experiment_df = client.experiments.run(
        name=arize_experiment_name,
        dataset=dataset_id,
        task=task,
        evaluators=ALL_EVALUATORS,
        dry_run=False,
    )

    metrics = extract_metrics(experiment_df)
    failures = _extract_failures(experiment_df)

    logger.info(
        "Evaluation complete: %s (metrics=%s, failures=%d)",
        arize_experiment_name,
        metrics.to_dict(),
        len(failures),
    )

    return metrics, failures
