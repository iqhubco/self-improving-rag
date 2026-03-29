"""Index pipeline configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class IndexPipelineConfig:
    """Configuration for the index pipeline.

    Controls chunking strategy, enrichment options, embedding model,
    and similarity metric for OpenSearch indexing.
    """

    chunk_size: int = 512
    chunk_overlap: int = 64
    split_strategy: str = "recursive"
    add_title_prefix: bool = True
    add_summary: bool = False
    add_keywords: bool = False
    add_hypothetical_questions: bool = False
    embedding_model: str = "text-embedding-3-small"
    embed_fields: list[str] = field(default_factory=lambda: ["text"])
    similarity_metric: str = "cosine"

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexPipelineConfig:
        """Deserialize config from a dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
