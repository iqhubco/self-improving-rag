"""Dynamic LangGraph RAG agent with configurable nodes.

Provides build_graph() for constructing a parameterized agent graph
based on AgentConfig, and a default graph for the LangGraph server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph


@dataclass
class State:
    """Graph state for the RAG agent."""

    messages: list[AnyMessage] = field(default_factory=list)
    docs: list[Document] = field(default_factory=list)
    search_query: str = ""


async def _query_transform_node(
    state: State,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Query transform wrapper for the graph node."""
    from agent.config import AgentConfig
    from agent.nodes.query_transform import query_transform

    agent_config: AgentConfig = config["configurable"]["agent_config"]
    return await query_transform(state, agent_config)


async def _retrieve_node(
    state: State,
    config: RunnableConfig,
    alias_name: str,
    embedding_model: str,
) -> dict[str, Any]:
    """Retrieve wrapper that uses search_query if available."""
    from agent.config import AgentConfig
    from agent.nodes.retrieve import retrieve

    agent_config: AgentConfig = config["configurable"]["agent_config"]

    # If query_transform set a search_query, temporarily inject it
    # so the retrieve node uses the transformed query.
    if state.search_query:
        from langchain_core.messages import HumanMessage

        proxy_state = State(
            messages=[HumanMessage(content=state.search_query)],
            docs=state.docs,
            search_query=state.search_query,
        )
        return await retrieve(proxy_state, agent_config, alias_name, embedding_model)

    return await retrieve(state, agent_config, alias_name, embedding_model)


async def _rerank_node(
    state: State,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Rerank wrapper for the graph node."""
    from agent.config import AgentConfig
    from agent.nodes.rerank import rerank

    agent_config: AgentConfig = config["configurable"]["agent_config"]
    return await rerank(state, agent_config)


async def _generate_node(
    state: State,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Generate wrapper for the graph node."""
    from agent.config import AgentConfig
    from agent.nodes.generate import generate

    agent_config: AgentConfig = config["configurable"]["agent_config"]
    return await generate(state, agent_config)


async def _self_check_node(
    state: State,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Self-check wrapper for the graph node."""
    from agent.config import AgentConfig
    from agent.nodes.self_check import self_check

    agent_config: AgentConfig = config["configurable"]["agent_config"]
    return await self_check(state, agent_config)


def build_graph(
    agent_config: Any,
    alias_name: str,
    embedding_model: str = "text-embedding-3-small",
) -> CompiledStateGraph:  # type: ignore[type-arg]
    """Build a LangGraph StateGraph based on AgentConfig.

    Dynamically adds optional nodes (query_transform, rerank, self_check)
    based on the agent configuration. Always includes retrieve and generate.

    Args:
        agent_config: AgentConfig instance controlling graph structure.
        alias_name: OpenSearch alias name for retrieval.
        embedding_model: Embedding model name for query vectors.

    Returns:
        Compiled LangGraph graph ready for invocation.
    """
    has_query_transform = (
        agent_config.query_rewrite or agent_config.query_decompose or agent_config.hyde
    )
    has_rerank = agent_config.use_reranker
    has_self_check = agent_config.self_check

    builder: StateGraph[State] = StateGraph(State)

    # Always add retrieve and generate.
    retrieve_fn = partial(
        _retrieve_node,
        alias_name=alias_name,
        embedding_model=embedding_model,
    )
    builder.add_node("retrieve", retrieve_fn)
    builder.add_node("generate", _generate_node)

    # Optionally add query_transform before retrieve.
    if has_query_transform:
        builder.add_node("query_transform", _query_transform_node)

    # Optionally add rerank between retrieve and generate.
    if has_rerank:
        builder.add_node("rerank", _rerank_node)

    # Optionally add self_check after generate.
    if has_self_check:
        builder.add_node("self_check", _self_check_node)

    # Wire edges based on active nodes.
    if has_query_transform:
        builder.add_edge("__start__", "query_transform")
        builder.add_edge("query_transform", "retrieve")
    else:
        builder.add_edge("__start__", "retrieve")

    if has_rerank:
        builder.add_edge("retrieve", "rerank")
        builder.add_edge("rerank", "generate")
    else:
        builder.add_edge("retrieve", "generate")

    if has_self_check:
        builder.add_edge("generate", "self_check")

    return builder.compile(name="RAG Agent")


# --- Default graph for LangGraph server (ui/ compatibility) ---
# Uses default AgentConfig and reads INDEX from environment as alias.


async def _default_retrieve(state: State) -> dict[str, Any]:
    """Default retrieve using environment INDEX and hardcoded settings."""
    from agent.retriever import default_retrieve

    return await default_retrieve(state)


async def _default_generate(state: State) -> dict[str, Any]:
    """Default generate using GPT-4o-mini and the standard RAG prompt."""
    from langchain_core.messages import AIMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    query = _extract_query(state)
    context = "\n\n".join(doc.page_content for doc in state.docs)

    template = (
        "You are an AI assistant tasked with answering questions based on "
        "provided context. Your goal is to provide accurate and relevant "
        "answers using only the information given.\n\n"
        "<context>\n{context}\n</context>\n\n"
        "<question>\n{query}\n</question>\n\n"
        "Instructions:\n"
        "1. Carefully read and analyze the provided context.\n"
        "2. Identify key information relevant to the question.\n"
        "3. Answer using only the information from the given context.\n"
        "4. If the context doesn't fully answer the question, state this.\n"
        "5. Do not use external knowledge.\n"
        "6. Keep your answer concise yet complete."
    )
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOpenAI(model="gpt-4o-mini")
    chain = prompt | llm | StrOutputParser()
    response = await chain.ainvoke({"query": query, "context": context})
    return {"messages": [AIMessage(content=response)]}


def _extract_query(state: State) -> str:
    """Extract text content from the last message in state."""
    message = state.messages[-1]
    if hasattr(message, "content"):
        return str(message.content)
    if isinstance(message, dict):
        return str(message.get("content", str(message)))
    return str(message)


# Default graph: simple retrieve -> generate (matches original behavior).
_default_builder: StateGraph[State] = StateGraph(State)
_default_builder.add_node("retrieve", _default_retrieve)
_default_builder.add_node("call_model", _default_generate)
_default_builder.add_edge("__start__", "retrieve")
_default_builder.add_edge("retrieve", "call_model")
graph = _default_builder.compile(name="New Graph")
