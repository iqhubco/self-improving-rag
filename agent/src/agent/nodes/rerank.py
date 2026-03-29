"""Rerank node using cross-encoder models from sentence-transformers."""

from __future__ import annotations

import logging
from typing import Any

from agent.config import AgentConfig

logger = logging.getLogger(__name__)


def _score_documents(
    query: str,
    docs: list[Any],
    model_name: str,
) -> list[tuple[float, Any]]:
    """Score documents against the query using a cross-encoder model.

    Args:
        query: The user query string.
        docs: List of LangChain Document objects.
        model_name: HuggingFace cross-encoder model identifier.

    Returns:
        List of (score, document) tuples sorted by descending score.
    """
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    pairs = [[query, doc.page_content] for doc in docs]
    scores: list[float] = [float(s) for s in model.predict(pairs)]

    scored = list(zip(scores, docs))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


async def rerank(
    state: Any,
    config: AgentConfig,
) -> dict[str, Any]:
    """Rerank retrieved documents using a cross-encoder model.

    When config.use_reranker is False, acts as a no-op and returns
    an empty dict (no state changes). When enabled, reranks
    state.docs and returns the top reranker_top_k documents.

    Args:
        state: Graph state with docs and messages.
        config: Agent configuration controlling reranking behavior.

    Returns:
        Dict with 'docs' key containing reranked documents, or empty dict.
    """
    if not config.use_reranker:
        logger.info("Reranker disabled, skipping")
        return {}

    docs = state.docs
    if not docs:
        logger.warning("No documents to rerank")
        return {"docs": []}

    # Extract query from messages.
    query = _extract_query(state)

    logger.info(
        "Reranking %d docs with %s, returning top %d",
        len(docs),
        config.reranker_model,
        config.reranker_top_k,
    )

    scored = _score_documents(query, docs, config.reranker_model)
    reranked = [doc for _, doc in scored[: config.reranker_top_k]]

    logger.info(
        "Reranked: top scores = %s",
        [f"{s:.4f}" for s, _ in scored[: config.reranker_top_k]],
    )

    return {"docs": reranked}


def _extract_query(state: Any) -> str:
    """Extract the user query from graph state.

    Args:
        state: Graph state with messages list.

    Returns:
        The query string from the last message.
    """
    message = state.messages[-1]
    if hasattr(message, "content"):
        content: str = message.content
        return content
    if isinstance(message, dict):
        return str(message.get("content", str(message)))
    return str(message)
