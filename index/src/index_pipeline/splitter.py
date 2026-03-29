"""Text splitter with configurable strategies."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

from index_pipeline.config import IndexPipelineConfig
from index_pipeline.parser import ParsedDocument

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A text chunk produced by the splitter.

    Attributes:
        text: The chunk text content.
        metadata: Provenance metadata (source, page, section, position).
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def split(
    parsed_docs: list[ParsedDocument],
    config: IndexPipelineConfig,
) -> list[Chunk]:
    """Split parsed documents into chunks using the configured strategy.

    Args:
        parsed_docs: Documents to split.
        config: Pipeline config controlling strategy, chunk_size, chunk_overlap.

    Returns:
        List of chunks with metadata.

    Raises:
        ValueError: If split_strategy is not recognized.
    """
    strategy = config.split_strategy
    logger.info(
        "Splitting %d documents with strategy=%s, chunk_size=%d, overlap=%d",
        len(parsed_docs),
        strategy,
        config.chunk_size,
        config.chunk_overlap,
    )

    if strategy == "fixed":
        chunks = _split_fixed(parsed_docs, config)
    elif strategy == "recursive":
        chunks = _split_recursive(parsed_docs, config)
    elif strategy == "semantic":
        chunks = _split_semantic(parsed_docs, config)
    elif strategy == "heading-based":
        chunks = _split_heading_based(parsed_docs, config)
    else:
        msg = f"Unknown split_strategy: {strategy}"
        raise ValueError(msg)

    logger.info("Produced %d chunks", len(chunks))
    return chunks


def _split_fixed(
    docs: list[ParsedDocument], config: IndexPipelineConfig
) -> list[Chunk]:
    """Split by fixed character count with overlap."""
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        strip_whitespace=True,
    )
    return _apply_langchain_splitter(docs, splitter)


def _split_recursive(
    docs: list[ParsedDocument], config: IndexPipelineConfig
) -> list[Chunk]:
    """Split using recursive character splitting."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        strip_whitespace=True,
    )
    return _apply_langchain_splitter(docs, splitter)


def _apply_langchain_splitter(
    docs: list[ParsedDocument],
    splitter: CharacterTextSplitter | RecursiveCharacterTextSplitter,
) -> list[Chunk]:
    """Apply a LangChain text splitter to documents."""
    chunks: list[Chunk] = []
    for doc in docs:
        texts = splitter.split_text(doc.text)
        for i, text in enumerate(texts):
            chunks.append(
                Chunk(
                    text=text,
                    metadata={
                        "source": doc.id,
                        "section": doc.metadata.get("section"),
                        "page": doc.metadata.get("page"),
                        "position": i,
                    },
                )
            )
    return chunks


def _split_semantic(
    docs: list[ParsedDocument], config: IndexPipelineConfig
) -> list[Chunk]:
    """Split on semantic boundaries using embedding similarity.

    Splits text into sentences, embeds them, and finds breakpoints
    where cosine similarity between consecutive sentences drops below
    a threshold.
    """
    all_chunks: list[Chunk] = []
    for doc in docs:
        sentences = _split_into_sentences(doc.text)
        if len(sentences) <= 1:
            all_chunks.append(
                Chunk(
                    text=doc.text.strip(),
                    metadata={
                        "source": doc.id,
                        "section": doc.metadata.get("section"),
                        "page": doc.metadata.get("page"),
                        "position": 0,
                    },
                )
            )
            continue

        embeddings = _embed_sentences(sentences)
        breakpoints = _find_semantic_breakpoints(embeddings, config.chunk_size)
        groups = _group_sentences(sentences, breakpoints, config.chunk_size)

        for i, group_text in enumerate(groups):
            all_chunks.append(
                Chunk(
                    text=group_text,
                    metadata={
                        "source": doc.id,
                        "section": doc.metadata.get("section"),
                        "page": doc.metadata.get("page"),
                        "position": i,
                    },
                )
            )
    return all_chunks


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using regex."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _embed_sentences(sentences: list[str]) -> list[list[float]]:
    """Embed sentences using OpenAI API."""
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY", "")
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=sentences,
    )
    return [item.embedding for item in response.data]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    arr_a = np.array(a)
    arr_b = np.array(b)
    dot = float(np.dot(arr_a, arr_b))
    norm = float(np.linalg.norm(arr_a) * np.linalg.norm(arr_b))
    if norm == 0:
        return 0.0
    return dot / norm


def _find_semantic_breakpoints(
    embeddings: list[list[float]], chunk_size: int
) -> list[int]:
    """Find sentence indices where semantic similarity drops.

    Uses the 25th percentile of consecutive cosine similarities as the
    threshold for breakpoints.

    Args:
        embeddings: List of sentence embeddings.
        chunk_size: Target chunk size (used as a soft guide).

    Returns:
        Sorted list of sentence indices where breaks should occur.
    """
    if len(embeddings) < 2:
        return []

    similarities: list[float] = []
    for i in range(len(embeddings) - 1):
        similarities.append(_cosine_similarity(embeddings[i], embeddings[i + 1]))

    threshold = float(np.percentile(similarities, 25))
    breakpoints = [i + 1 for i, sim in enumerate(similarities) if sim < threshold]
    return breakpoints


def _group_sentences(
    sentences: list[str], breakpoints: list[int], chunk_size: int
) -> list[str]:
    """Group sentences into chunks at breakpoints, respecting chunk_size.

    Args:
        sentences: List of sentences.
        breakpoints: Indices where semantic breaks occur.
        chunk_size: Maximum chunk size in characters.

    Returns:
        List of chunk texts.
    """
    break_set = set(breakpoints)
    groups: list[str] = []
    current: list[str] = []
    current_len = 0

    for i, sentence in enumerate(sentences):
        sentence_len = len(sentence)
        would_exceed = current_len + sentence_len + (1 if current else 0) > chunk_size

        if i in break_set or (would_exceed and current):
            groups.append(" ".join(current))
            current = [sentence]
            current_len = sentence_len
        else:
            current.append(sentence)
            current_len += sentence_len + (1 if len(current) > 1 else 0)

    if current:
        groups.append(" ".join(current))

    return groups


def _split_heading_based(
    docs: list[ParsedDocument], config: IndexPipelineConfig
) -> list[Chunk]:
    """Split on markdown/document headings.

    Splits at heading boundaries (lines starting with #), then further
    splits sections that exceed chunk_size using recursive splitting.
    """
    fallback = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        strip_whitespace=True,
    )

    all_chunks: list[Chunk] = []
    for doc in docs:
        sections = _extract_heading_sections(doc.text)
        for section_idx, (heading, body) in enumerate(sections):
            section_text = f"{heading}\n{body}".strip() if heading else body.strip()
            if not section_text:
                continue

            if len(section_text) <= config.chunk_size:
                all_chunks.append(
                    Chunk(
                        text=section_text,
                        metadata={
                            "source": doc.id,
                            "section": doc.metadata.get("section"),
                            "page": doc.metadata.get("page"),
                            "position": section_idx,
                        },
                    )
                )
            else:
                sub_texts = fallback.split_text(section_text)
                for sub_i, sub_text in enumerate(sub_texts):
                    all_chunks.append(
                        Chunk(
                            text=sub_text,
                            metadata={
                                "source": doc.id,
                                "section": doc.metadata.get("section"),
                                "page": doc.metadata.get("page"),
                                "position": section_idx * 100 + sub_i,
                            },
                        )
                    )
    return all_chunks


def _extract_heading_sections(text: str) -> list[tuple[str, str]]:
    """Extract sections delimited by markdown headings.

    Args:
        text: Document text, possibly with markdown headings.

    Returns:
        List of (heading, body) tuples. First element may have empty heading.
    """
    lines = text.split("\n")
    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in lines:
        if line.strip().startswith("#"):
            if current_lines or current_heading:
                sections.append((current_heading, current_lines))
            current_heading = line.strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines or current_heading:
        sections.append((current_heading, current_lines))

    return [(h, "\n".join(body_lines)) for h, body_lines in sections]
