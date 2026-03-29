"""Tests for build_graph dynamic graph assembly."""

import sys
from unittest.mock import MagicMock

# Mock instrumentation before importing agent modules to avoid
# requiring Arize environment variables in tests.
sys.modules["agent.instrumentation"] = MagicMock()

from agent.config import AgentConfig
from agent.graph import build_graph


def _node_names(compiled):
    return set(compiled.get_graph().nodes.keys()) - {"__start__", "__end__"}


def test_default_config_has_retrieve_and_generate():
    """Default AgentConfig produces graph with retrieve and generate only."""
    config = AgentConfig()
    compiled = build_graph(config, alias_name="test_active")
    names = _node_names(compiled)
    assert "retrieve" in names
    assert "generate" in names
    assert "query_transform" not in names
    assert "rerank" not in names
    assert "self_check" not in names


def test_query_rewrite_adds_query_transform():
    """Enabling query_rewrite adds query_transform node."""
    config = AgentConfig(query_rewrite=True)
    compiled = build_graph(config, alias_name="test_active")
    names = _node_names(compiled)
    assert "query_transform" in names
    assert "retrieve" in names
    assert "generate" in names


def test_hyde_adds_query_transform():
    """Enabling hyde adds query_transform node."""
    config = AgentConfig(hyde=True)
    compiled = build_graph(config, alias_name="test_active")
    assert "query_transform" in _node_names(compiled)


def test_reranker_adds_rerank():
    """Enabling use_reranker adds rerank node."""
    config = AgentConfig(use_reranker=True)
    compiled = build_graph(config, alias_name="test_active")
    names = _node_names(compiled)
    assert "rerank" in names
    assert "retrieve" in names
    assert "generate" in names


def test_self_check_adds_self_check():
    """Enabling self_check adds self_check node."""
    config = AgentConfig(self_check=True)
    compiled = build_graph(config, alias_name="test_active")
    assert "self_check" in _node_names(compiled)


def test_all_nodes_enabled():
    """Enabling all optional nodes produces full pipeline."""
    config = AgentConfig(
        query_rewrite=True,
        use_reranker=True,
        self_check=True,
    )
    compiled = build_graph(config, alias_name="test_active")
    assert _node_names(compiled) == {
        "query_transform",
        "retrieve",
        "rerank",
        "generate",
        "self_check",
    }


def test_embedding_model_parameter():
    """build_graph accepts custom embedding_model parameter."""
    config = AgentConfig()
    compiled = build_graph(
        config,
        alias_name="test_active",
        embedding_model="text-embedding-3-large",
    )
    assert "retrieve" in _node_names(compiled)


def test_default_graph_exists():
    """The default graph export still works for LangGraph server."""
    from agent.graph import graph

    assert graph is not None
    names = _node_names(graph)
    assert "retrieve" in names
    assert "call_model" in names
