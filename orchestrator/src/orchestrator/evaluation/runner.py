"""Evaluation runner using Arize AX experiments.

Invokes the LangGraph agent against a test dataset and collects results
via the Arize experiment framework.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from arize import ArizeClient
from arize.experiments import EvaluationResult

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


# --- Evaluator functions ---


def recall_at_1_evaluator(output: Any, dataset_row: Any) -> EvaluationResult:
    """Check if top-1 retrieved doc matches relevant_passage_id."""
    relevant_passage_id = (
        dataset_row.get("relevant_passage_id") if dataset_row else None
    )
    docs = output.get("docs", []) if isinstance(output, dict) else []
    if not docs:
        return EvaluationResult(score=0.0, label="fail", explanation="no docs returned")
    source = docs[0].get("metadata", {}).get("source", "")
    is_ok = source == relevant_passage_id
    return EvaluationResult(
        score=float(is_ok),
        label="pass" if is_ok else "fail",
        explanation=f"source: {source}, relevant_passage_id: {relevant_passage_id}",
    )


def recall_at_5_evaluator(output: Any, dataset_row: Any) -> EvaluationResult:
    """Check if relevant_passage_id appears in top-5 retrieved docs."""
    relevant_passage_id = (
        dataset_row.get("relevant_passage_id") if dataset_row else None
    )
    docs = output.get("docs", []) if isinstance(output, dict) else []
    if not docs:
        return EvaluationResult(score=0.0, label="fail", explanation="no docs returned")
    sources = [doc.get("metadata", {}).get("source", "") for doc in docs[:5]]
    is_ok = relevant_passage_id in sources
    rank = sources.index(relevant_passage_id) + 1 if is_ok else None
    return EvaluationResult(
        score=float(is_ok),
        label="pass" if is_ok else "fail",
        explanation=(
            f"relevant_passage_id: {relevant_passage_id}, "
            f"found_at_rank: {rank}, sources: {sources}"
        ),
    )


def _llm_judge(
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    """Call GPT-4o as a judge and return parsed JSON response."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    payload = json.dumps(
        {
            "model": "gpt-4o",
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    result: dict[str, Any] = json.loads(content)
    return result


_HALLUCINATION_SYSTEM = (
    "You are an expert judge evaluating whether an AI answer contains hallucinations. "
    "A hallucination is any claim NOT supported by the provided context. "
    'Respond with JSON: {"score": <0.0-1.0>, "label": "pass"|"fail", "explanation": "..."} '
    "where score is the hallucination rate (0.0 = no hallucination, 1.0 = fully hallucinated)."
)

_FAITHFULNESS_SYSTEM = (
    "You are an expert judge evaluating faithfulness of an AI answer to the provided context. "
    "Faithfulness measures how well the answer sticks to information in the context. "
    'Respond with JSON: {"score": <0.0-1.0>, "label": "pass"|"fail", "explanation": "..."} '
    "where score is faithfulness (1.0 = perfectly faithful, 0.0 = completely unfaithful)."
)

_ANSWER_RELEVANCE_SYSTEM = (
    "You are an expert judge evaluating how relevant an AI answer is to the user's question. "
    'Respond with JSON: {"score": <0.0-1.0>, "label": "pass"|"fail", "explanation": "..."} '
    "where score is relevance (1.0 = perfectly relevant, 0.0 = completely irrelevant)."
)

_CONTEXT_RELEVANCE_SYSTEM = (
    "You are an expert judge evaluating how relevant the retrieved context is to the user's question. "
    'Respond with JSON: {"score": <0.0-1.0>, "label": "pass"|"fail", "explanation": "..."} '
    "where score is relevance (1.0 = perfectly relevant, 0.0 = completely irrelevant)."
)


def _extract_answer(output: Any) -> str:
    """Extract the text answer from agent output."""
    if not isinstance(output, dict):
        return str(output)
    messages = output.get("messages", [])
    if messages:
        last = messages[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        if hasattr(last, "content"):
            return str(last.content)
    return ""


def _extract_context(output: Any) -> str:
    """Extract concatenated context text from agent output docs."""
    if not isinstance(output, dict):
        return ""
    docs = output.get("docs", [])
    texts: list[str] = []
    for doc in docs:
        if isinstance(doc, dict):
            texts.append(str(doc.get("page_content", doc.get("text", ""))))
        elif hasattr(doc, "page_content"):
            texts.append(str(doc.page_content))
    return "\n\n".join(texts)


def hallucination_evaluator(output: Any, dataset_row: Any) -> EvaluationResult:
    """LLM-as-judge evaluator for hallucination rate."""
    if not isinstance(output, dict) or not output.get("docs"):
        return EvaluationResult(score=1.0, label="fail", explanation="no docs returned")
    answer = _extract_answer(output)
    context = _extract_context(output)
    question = dataset_row.get("question", "") if dataset_row else ""
    user_prompt = f"Question: {question}\n\nContext:\n{context}\n\nAnswer: {answer}"
    result = _llm_judge(_HALLUCINATION_SYSTEM, user_prompt)
    return EvaluationResult(
        score=float(result.get("score", 1.0)),
        label=str(result.get("label", "fail")),
        explanation=str(result.get("explanation", "")),
    )


def faithfulness_evaluator(output: Any, dataset_row: Any) -> EvaluationResult:
    """LLM-as-judge evaluator for faithfulness."""
    if not isinstance(output, dict) or not output.get("docs"):
        return EvaluationResult(score=0.0, label="fail", explanation="no docs returned")
    answer = _extract_answer(output)
    context = _extract_context(output)
    question = dataset_row.get("question", "") if dataset_row else ""
    user_prompt = f"Question: {question}\n\nContext:\n{context}\n\nAnswer: {answer}"
    result = _llm_judge(_FAITHFULNESS_SYSTEM, user_prompt)
    return EvaluationResult(
        score=float(result.get("score", 0.0)),
        label=str(result.get("label", "fail")),
        explanation=str(result.get("explanation", "")),
    )


def answer_relevance_evaluator(output: Any, dataset_row: Any) -> EvaluationResult:
    """LLM-as-judge evaluator for answer relevance."""
    answer = _extract_answer(output)
    question = dataset_row.get("question", "") if dataset_row else ""
    user_prompt = f"Question: {question}\n\nAnswer: {answer}"
    result = _llm_judge(_ANSWER_RELEVANCE_SYSTEM, user_prompt)
    return EvaluationResult(
        score=float(result.get("score", 0.0)),
        label=str(result.get("label", "fail")),
        explanation=str(result.get("explanation", "")),
    )


def context_relevance_evaluator(output: Any, dataset_row: Any) -> EvaluationResult:
    """LLM-as-judge evaluator for context relevance."""
    if not isinstance(output, dict) or not output.get("docs"):
        return EvaluationResult(score=0.0, label="fail", explanation="no docs returned")
    context = _extract_context(output)
    question = dataset_row.get("question", "") if dataset_row else ""
    user_prompt = f"Question: {question}\n\nRetrieved Context:\n{context}"
    result = _llm_judge(_CONTEXT_RELEVANCE_SYSTEM, user_prompt)
    return EvaluationResult(
        score=float(result.get("score", 0.0)),
        label=str(result.get("label", "fail")),
        explanation=str(result.get("explanation", "")),
    )


# --- Metrics extraction ---


def extract_metrics(experiment_df: Any) -> Metrics:
    """Extract aggregated metrics from an Arize experiment DataFrame.

    Args:
        experiment_df: DataFrame returned by ArizeClient.experiments.run().

    Returns:
        Aggregated Metrics across all examples.
    """
    metrics = Metrics()
    evaluator_columns = {
        "hallucination_evaluator": "hallucination_rate",
        "faithfulness_evaluator": "faithfulness",
        "recall_at_1_evaluator": "recall_at_1",
        "recall_at_5_evaluator": "recall_at_5",
        "answer_relevance_evaluator": "answer_relevance",
        "context_relevance_evaluator": "context_relevance",
    }
    for col_prefix, metric_name in evaluator_columns.items():
        score_col = f"eval.{col_prefix}.score"
        if score_col in experiment_df.columns:
            mean_score = float(experiment_df[score_col].mean())
            setattr(metrics, metric_name, mean_score)
    return metrics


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


ALL_EVALUATORS = [
    recall_at_1_evaluator,
    recall_at_5_evaluator,
    hallucination_evaluator,
    faithfulness_evaluator,
    answer_relevance_evaluator,
    context_relevance_evaluator,
]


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
