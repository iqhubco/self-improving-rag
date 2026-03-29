"""Chunk enricher with LLM-powered enrichments."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from index_pipeline.config import IndexPipelineConfig
from index_pipeline.splitter import Chunk

logger = logging.getLogger(__name__)


@dataclass
class EnrichedChunk:
    """A chunk with optional LLM-generated enrichments.

    Attributes:
        text: The chunk text content (possibly with title prefix).
        metadata: Provenance metadata from the original chunk.
        summary: One-sentence LLM-generated summary.
        keywords: LLM-extracted keywords.
        hypothetical_questions: LLM-generated questions this chunk answers.
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    summary: str | None = None
    keywords: list[str] | None = None
    hypothetical_questions: list[str] | None = None


def enrich(
    chunks: list[Chunk],
    config: IndexPipelineConfig,
) -> list[EnrichedChunk]:
    """Enrich chunks with optional LLM-powered augmentations.

    Args:
        chunks: Chunks to enrich.
        config: Pipeline config controlling which enrichments to apply.

    Returns:
        List of enriched chunks.
    """
    logger.info(
        "Enriching %d chunks (title_prefix=%s, summary=%s, keywords=%s, hyp_questions=%s)",
        len(chunks),
        config.add_title_prefix,
        config.add_summary,
        config.add_keywords,
        config.add_hypothetical_questions,
    )

    needs_llm = (
        config.add_summary or config.add_keywords or config.add_hypothetical_questions
    )
    client: OpenAI | None = None
    if needs_llm:
        client = _get_client()

    enriched: list[EnrichedChunk] = []
    for i, chunk in enumerate(chunks):
        text = chunk.text

        if config.add_title_prefix:
            text = _prepend_title(text, chunk.metadata)

        summary: str | None = None
        keywords: list[str] | None = None
        hypothetical_questions: list[str] | None = None

        if config.add_summary and client is not None:
            summary = _generate_summary(client, chunk.text)

        if config.add_keywords and client is not None:
            keywords = _generate_keywords(client, chunk.text)

        if config.add_hypothetical_questions and client is not None:
            hypothetical_questions = _generate_hypothetical_questions(
                client, chunk.text
            )

        enriched.append(
            EnrichedChunk(
                text=text,
                metadata=chunk.metadata,
                summary=summary,
                keywords=keywords,
                hypothetical_questions=hypothetical_questions,
            )
        )

        if (i + 1) % 50 == 0:
            logger.info("Enriched %d/%d chunks", i + 1, len(chunks))

    logger.info("Enrichment complete: %d chunks", len(enriched))
    return enriched


def _get_client() -> OpenAI:
    """Create an OpenAI client from environment."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    return OpenAI(api_key=api_key)


def _prepend_title(text: str, metadata: dict[str, Any]) -> str:
    """Prepend document/section title to chunk text."""
    section = metadata.get("section")
    source = metadata.get("source")
    prefix = section or source
    if prefix:
        return f"{prefix}: {text}"
    return text


def _generate_summary(client: OpenAI, text: str) -> str:
    """Generate a one-sentence summary of a chunk via LLM."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": "Summarize the following text in exactly one concise sentence.",
            },
            {"role": "user", "content": text},
        ],
        max_tokens=150,
    )
    content = response.choices[0].message.content
    return content.strip() if content else ""


def _generate_keywords(client: OpenAI, text: str) -> list[str]:
    """Extract 3-5 keywords from a chunk via LLM."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract 3 to 5 keywords from the following text. "
                    "Return only the keywords, one per line, no numbering."
                ),
            },
            {"role": "user", "content": text},
        ],
        max_tokens=100,
    )
    content = response.choices[0].message.content or ""
    return [kw.strip() for kw in content.strip().splitlines() if kw.strip()]


def _generate_hypothetical_questions(client: OpenAI, text: str) -> list[str]:
    """Generate 2-3 questions this chunk could answer (HyDE-style)."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Given the following text, generate 2 to 3 questions that "
                    "this text would answer. Return only the questions, one per "
                    "line, no numbering."
                ),
            },
            {"role": "user", "content": text},
        ],
        max_tokens=200,
    )
    content = response.choices[0].message.content or ""
    return [q.strip() for q in content.strip().splitlines() if q.strip()]
