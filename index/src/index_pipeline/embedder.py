"""Embedder with configurable model and field selection."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from index_pipeline.config import IndexPipelineConfig
from index_pipeline.enricher import EnrichedChunk

logger = logging.getLogger(__name__)

# Mapping of model names to their embedding dimensions.
MODEL_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}

BATCH_SIZE = 100


@dataclass
class EmbeddedChunk:
    """A chunk with its embedding vector.

    Attributes:
        text: The chunk text content.
        metadata: Provenance metadata from the original chunk.
        summary: One-sentence LLM-generated summary.
        keywords: LLM-extracted keywords.
        hypothetical_questions: LLM-generated questions this chunk answers.
        embedding: The embedding vector.
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    summary: str | None = None
    keywords: list[str] | None = None
    hypothetical_questions: list[str] | None = None
    embedding: list[float] = field(default_factory=list)


def embed(
    chunks: list[EnrichedChunk],
    config: IndexPipelineConfig,
) -> list[EmbeddedChunk]:
    """Generate embeddings for enriched chunks.

    Args:
        chunks: Enriched chunks to embed.
        config: Pipeline config with embedding_model and embed_fields.

    Returns:
        List of embedded chunks with embedding vectors.
    """
    model = config.embedding_model
    if model not in MODEL_DIMENSIONS:
        msg = (
            f"Unsupported embedding model: {model}. Supported: {list(MODEL_DIMENSIONS)}"
        )
        raise ValueError(msg)

    logger.info(
        "Embedding %d chunks with model=%s, embed_fields=%s",
        len(chunks),
        model,
        config.embed_fields,
    )

    texts = [_build_embed_text(chunk, config.embed_fields) for chunk in chunks]
    client = _get_client()
    all_embeddings = _batch_embed(client, texts, model)

    result: list[EmbeddedChunk] = []
    for chunk, emb in zip(chunks, all_embeddings):
        result.append(
            EmbeddedChunk(
                text=chunk.text,
                metadata=chunk.metadata,
                summary=chunk.summary,
                keywords=chunk.keywords,
                hypothetical_questions=chunk.hypothetical_questions,
                embedding=emb,
            )
        )

    logger.info("Embedding complete: %d chunks", len(result))
    return result


def _get_client() -> OpenAI:
    """Create an OpenAI client from environment."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    return OpenAI(api_key=api_key)


def _build_embed_text(chunk: EnrichedChunk, embed_fields: list[str]) -> str:
    """Concatenate selected fields into a single string for embedding.

    Args:
        chunk: The enriched chunk.
        embed_fields: Which fields to include (e.g. ['text'], ['text', 'summary']).

    Returns:
        Concatenated text for embedding.
    """
    parts: list[str] = []

    for f in embed_fields:
        if f == "text":
            parts.append(chunk.text)
        elif f == "summary" and chunk.summary:
            parts.append(chunk.summary)
        elif f == "hypothetical_questions" and chunk.hypothetical_questions:
            parts.append(" ".join(chunk.hypothetical_questions))

    return "\n".join(parts)


def _batch_embed(
    client: OpenAI,
    texts: list[str],
    model: str,
) -> list[list[float]]:
    """Embed texts in batches via OpenAI API.

    Args:
        client: OpenAI client.
        texts: Texts to embed.
        model: Embedding model name.

    Returns:
        List of embedding vectors in the same order as input texts.
    """
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        logger.info(
            "Embedding batch %d-%d of %d",
            start + 1,
            min(start + len(batch), len(texts)),
            len(texts),
        )
        response = client.embeddings.create(input=batch, model=model)
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings
