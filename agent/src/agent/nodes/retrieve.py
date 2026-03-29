"""Retrieve node with vector, keyword, and hybrid search support."""

from __future__ import annotations

import logging
import os
from typing import Any

import aiohttp
from langchain_core.documents import Document

from agent.config import AgentConfig

logger = logging.getLogger(__name__)

# Default embedding model and dimensions for query embedding.
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


async def _generate_query_embedding(
    query: str,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[float]:
    """Generate an embedding vector for the query via OpenAI API.

    Args:
        query: The search query text.
        model: OpenAI embedding model name.

    Returns:
        Embedding vector as list of floats.
    """
    async with aiohttp.ClientSession() as session:
        async with session.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "input": query,
            },
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            data = await resp.json()
            embedding: list[float] = data["data"][0]["embedding"]
            return embedding


def _build_vector_query(
    embedding: list[float],
    k: int,
) -> dict[str, Any]:
    """Build a kNN vector search query.

    Args:
        embedding: Query embedding vector.
        k: Number of results to return.

    Returns:
        OpenSearch query body for kNN search.
    """
    return {
        "size": k,
        "query": {
            "knn": {
                "embedding": {
                    "vector": embedding,
                    "k": k,
                },
            },
        },
    }


def _build_keyword_query(
    query: str,
    k: int,
) -> dict[str, Any]:
    """Build a BM25 keyword search query.

    Args:
        query: The search query text.
        k: Number of results to return.

    Returns:
        OpenSearch query body for BM25 search.
    """
    return {
        "size": k,
        "query": {
            "match": {
                "text": {
                    "query": query,
                },
            },
        },
    }


def _build_hybrid_query(
    query: str,
    embedding: list[float],
    k: int,
    alpha: float,
) -> dict[str, Any]:
    """Build a hybrid query combining kNN vector and BM25 keyword search.

    Uses a bool query with should clauses, weighting vector and keyword
    scores via the alpha parameter (1.0 = pure vector, 0.0 = pure keyword).

    Args:
        query: The search query text.
        embedding: Query embedding vector.
        k: Number of results to return.
        alpha: Weight for vector vs keyword (0.0-1.0).

    Returns:
        OpenSearch query body for hybrid search.
    """
    vector_boost = alpha
    keyword_boost = 1.0 - alpha

    return {
        "size": k,
        "query": {
            "bool": {
                "should": [
                    {
                        "knn": {
                            "embedding": {
                                "vector": embedding,
                                "k": k,
                            },
                        },
                    },
                    {
                        "match": {
                            "text": {
                                "query": query,
                                "boost": keyword_boost / vector_boost
                                if vector_boost > 0
                                else 1.0,
                            },
                        },
                    },
                ],
            },
        },
    }


def _parse_hits(hits: list[dict[str, Any]]) -> list[Document]:
    """Parse OpenSearch hits into LangChain Document objects.

    Args:
        hits: Raw hits from OpenSearch response.

    Returns:
        List of Document objects.
    """
    docs: list[Document] = []
    for hit in hits:
        source = hit.get("_source", {})
        metadata: dict[str, Any] = source.get("metadata", {})
        metadata["_score"] = hit.get("_score", 0.0)

        docs.append(
            Document(
                page_content=source.get("text", ""),
                metadata=metadata,
            )
        )
    return docs


async def retrieve(
    state: Any,
    config: AgentConfig,
    alias_name: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Retrieve relevant documents from OpenSearch based on config.

    Queries the OpenSearch alias (not the index directly) so it always
    hits the latest indexed data. Supports vector, keyword, and hybrid
    search modes.

    Args:
        state: Graph state with messages.
        config: Agent configuration controlling search behavior.
        alias_name: OpenSearch alias to query (e.g. {experiment_id}_active).
        embedding_model: Embedding model for query vectors.

    Returns:
        Dict with 'docs' key containing retrieved documents.
    """
    from opensearchpy import AsyncOpenSearch

    query = _extract_query(state)
    k = config.retrieval_k
    search_type = config.search_type

    logger.info(
        "Retrieving docs: search_type=%s, k=%d, alias=%s",
        search_type,
        k,
        alias_name,
    )

    # Build the appropriate query.
    if search_type == "keyword":
        body = _build_keyword_query(query, k)
    else:
        embedding = await _generate_query_embedding(query, embedding_model)
        if search_type == "vector":
            body = _build_vector_query(embedding, k)
        else:
            # Default to hybrid.
            body = _build_hybrid_query(query, embedding, k, config.hybrid_alpha)

    # Execute search against the alias.
    client = AsyncOpenSearch(
        hosts=[{"host": os.environ["HOST"], "port": 443}],
        http_auth=(os.environ["USERNAME"], os.environ["PASSWORD"]),
        use_ssl=True,
        verify_certs=True,
    )
    try:
        resp: dict[str, Any] = await client.search(index=alias_name, body=body)
        hits: list[dict[str, Any]] = resp.get("hits", {}).get("hits", [])
        docs = _parse_hits(hits)
        logger.info("Retrieved %d documents", len(docs))
    finally:
        await client.close()

    return {"docs": docs}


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
