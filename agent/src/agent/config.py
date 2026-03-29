"""AgentConfig dataclass for parameterized RAG agent configuration."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass
class AgentConfig:
    """Configuration for the parameterized RAG agent.

    Controls query transformation, retrieval, reranking, generation,
    and self-checking behavior.
    """

    query_rewrite: bool = False
    query_decompose: bool = False
    hyde: bool = False
    retrieval_k: int = 5
    search_type: str = "hybrid"
    hybrid_alpha: float = 0.5
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_k: int = 3
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.1
    system_prompt: str = "default"
    max_context_tokens: int = 4000
    citation_mode: bool = True
    self_check: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a JSON-compatible dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentConfig:
        """Deserialize config from a dictionary, ignoring unknown keys."""
        known_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)
