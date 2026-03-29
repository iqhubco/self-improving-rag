"""Arize evaluator functions for RAG quality assessment.

Defines code evaluators (recall) and LLM-as-judge evaluators
(hallucination, faithfulness, answer relevance, context relevance)
matching the Arize SDK v8 signature: fn(output, dataset_row) -> EvaluationResult.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any

from arize.experiments import EvaluationResult

logger = logging.getLogger(__name__)


# --- Helper functions ---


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


# --- LLM judge system prompts ---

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


# --- Code evaluators ---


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


# --- LLM-as-judge evaluators ---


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


ALL_EVALUATORS = [
    recall_at_1_evaluator,
    recall_at_5_evaluator,
    hallucination_evaluator,
    faithfulness_evaluator,
    answer_relevance_evaluator,
    context_relevance_evaluator,
]
