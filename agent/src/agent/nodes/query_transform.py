"""Query transform node with rewrite, decompose, and HyDE support."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import aiohttp

from agent.config import AgentConfig

logger = logging.getLogger(__name__)


async def _llm_call(system_prompt: str, user_prompt: str) -> str:
    """Call OpenAI chat API and return the assistant message content.

    Args:
        system_prompt: System message for the LLM.
        user_prompt: User message for the LLM.

    Returns:
        The assistant's response text.
    """
    async with aiohttp.ClientSession() as session:
        async with session.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o-mini",
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            data = await resp.json()
            content: str = data["choices"][0]["message"]["content"]
            return content


async def _rewrite_query(query: str) -> str:
    """Rewrite the user query for better retrieval.

    Args:
        query: Original user query.

    Returns:
        Rewritten query optimized for search.
    """
    system_prompt = (
        "You are a query rewriting assistant. Rewrite the user's question "
        "to be more effective for document retrieval. Make it more specific, "
        "remove ambiguity, and include relevant keywords. "
        "Return ONLY the rewritten query, nothing else."
    )
    result = await _llm_call(system_prompt, query)
    logger.info("Rewrote query: '%s' -> '%s'", query, result.strip())
    return result.strip()


async def _decompose_query(query: str) -> list[str]:
    """Break a complex query into simpler sub-queries.

    Args:
        query: Original user query.

    Returns:
        List of sub-queries.
    """
    system_prompt = (
        "You are a query decomposition assistant. Break the user's complex "
        "question into 2-4 simpler sub-questions that, when answered together, "
        "would fully address the original question. "
        "Return the sub-questions as a JSON array of strings. "
        'Example: ["What is X?", "How does X relate to Y?"]'
    )
    result = await _llm_call(system_prompt, query)
    sub_queries: list[str] = json.loads(result.strip())
    logger.info("Decomposed query into %d sub-queries", len(sub_queries))
    return sub_queries


async def _generate_hypothetical_document(query: str) -> str:
    """Generate a hypothetical document that would answer the query (HyDE).

    Args:
        query: Original user query.

    Returns:
        Hypothetical document passage.
    """
    system_prompt = (
        "You are a document generation assistant. Given the user's question, "
        "write a short paragraph (3-5 sentences) that would be a perfect "
        "passage from a document answering this question. Write it as if it "
        "were extracted from an authoritative reference document. "
        "Return ONLY the passage, nothing else."
    )
    result = await _llm_call(system_prompt, query)
    logger.info("Generated hypothetical document for HyDE")
    return result.strip()


async def query_transform(
    state: Any,
    config: AgentConfig,
) -> dict[str, Any]:
    """Transform the user query based on config flags.

    Applies optional query rewrite, decomposition, and HyDE transformations.
    Skips all transformations if all flags are False.

    Args:
        state: Graph state with messages.
        config: Agent configuration controlling query transforms.

    Returns:
        Dict with 'search_query' key containing the transformed query.
    """
    original_query = _extract_query(state)

    # No transformations enabled — pass through original query.
    if not config.query_rewrite and not config.query_decompose and not config.hyde:
        logger.info("No query transforms enabled, using original query")
        return {"search_query": original_query}

    search_query = original_query

    # Apply query rewrite.
    if config.query_rewrite:
        search_query = await _rewrite_query(search_query)

    # Apply query decomposition — join sub-queries into a single search string.
    if config.query_decompose:
        sub_queries = await _decompose_query(original_query)
        # Combine sub-queries with the (possibly rewritten) main query.
        all_queries = [search_query, *sub_queries]
        search_query = " ".join(all_queries)
        logger.info("Combined query with %d sub-queries", len(sub_queries))

    # Apply HyDE — replace search query with hypothetical document.
    if config.hyde:
        hypothetical_doc = await _generate_hypothetical_document(original_query)
        search_query = hypothetical_doc

    return {"search_query": search_query}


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
