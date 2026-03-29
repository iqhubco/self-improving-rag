"""Default retriever for LangGraph server backward compatibility.

Uses the original OpenSearch kNN retriever with environment-based config
(HOST, USERNAME, PASSWORD, INDEX). This preserves the existing ui/ chat
interface behavior.
"""

from __future__ import annotations

import os
from typing import Any

import aiohttp
from langchain_core.documents import Document


async def _generate_embedding(input_text: str) -> list[float]:
    """Generate an embedding vector via OpenAI text-embedding-3-large.

    Args:
        input_text: Text to embed.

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
                "model": "text-embedding-3-large",
                "input": input_text,
                "dimensions": 1024,
            },
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            data = await resp.json()
            embedding: list[float] = data["data"][0]["embedding"]
            return embedding


async def default_retrieve(state: Any) -> dict[str, Any]:
    """Retrieve documents using the original kNN search against INDEX.

    Args:
        state: Graph state with messages.

    Returns:
        Dict with 'docs' key containing retrieved documents.
    """
    from opensearchpy import AsyncOpenSearch

    message = state.messages[-1]
    if hasattr(message, "content"):
        query: str = message.content
    elif isinstance(message, dict):
        query = str(message.get("content", str(message)))
    else:
        query = str(message)

    embedding = await _generate_embedding(query)

    client = AsyncOpenSearch(
        hosts=[{"host": os.environ["HOST"], "port": 443}],
        http_auth=(os.environ["USERNAME"], os.environ["PASSWORD"]),
        use_ssl=True,
        verify_certs=True,
    )

    try:
        knn_query = {
            "size": 10,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": embedding,
                        "k": 10,
                    },
                },
            },
        }

        resp: dict[str, Any] = await client.search(
            index=os.environ["INDEX"],
            body=knn_query,
        )

        docs: list[Document] = []
        for hit in resp["hits"]["hits"]:
            docs.append(
                Document(
                    page_content=hit["_source"].get("chunk", ""),
                    metadata=hit["_source"].get("metadata", {}),
                )
            )
    finally:
        await client.close()

    return {"docs": docs}
