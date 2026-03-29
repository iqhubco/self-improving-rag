"""Generate node with configurable LLM and prompt selection."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from agent.config import AgentConfig
from agent.prompts import PROMPT_LIBRARY

logger = logging.getLogger(__name__)


def _truncate_context(context: str, max_tokens: int) -> str:
    """Truncate context to approximate token limit.

    Uses a rough heuristic of ~4 characters per token to estimate
    and enforce the max_context_tokens budget.

    Args:
        context: The full context string.
        max_tokens: Maximum number of tokens allowed.

    Returns:
        The (possibly truncated) context string.
    """
    max_chars = max_tokens * 4
    if len(context) <= max_chars:
        return context
    logger.info(
        "Truncating context from %d to %d chars (~%d tokens)",
        len(context),
        max_chars,
        max_tokens,
    )
    return context[:max_chars]


def _is_openai_model(model: str) -> bool:
    """Check if the model name is an OpenAI model."""
    return model.startswith("gpt-")


def _is_anthropic_model(model: str) -> bool:
    """Check if the model name is an Anthropic model."""
    return model.startswith("claude-")


async def generate(
    state: Any,
    config: AgentConfig,
) -> dict[str, Any]:
    """Generate a response using the configured LLM and prompt.

    Selects the appropriate LLM provider (OpenAI or Anthropic) based on
    config.llm_model, formats the prompt from PROMPT_LIBRARY, truncates
    context to max_context_tokens, and generates a response.

    Args:
        state: Graph state with messages and docs.
        config: Agent configuration controlling generation.

    Returns:
        Dict with 'messages' key containing the AIMessage response.
    """
    query = _extract_query(state)

    # Build context from retrieved docs.
    context = "\n\n".join(
        doc.page_content for doc in state.docs if hasattr(doc, "page_content")
    )

    # Truncate context to max tokens.
    context = _truncate_context(context, config.max_context_tokens)

    # Get prompt template.
    prompt_key = config.system_prompt
    if prompt_key not in PROMPT_LIBRARY:
        logger.warning("Prompt '%s' not found, using 'default'", prompt_key)
        prompt_key = "default"

    prompt_template = PROMPT_LIBRARY[prompt_key]
    formatted_prompt = prompt_template.format(context=context, query=query)

    # Select and call LLM based on model name.
    model = config.llm_model
    llm: BaseChatModel
    if _is_openai_model(model):
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=model, temperature=config.temperature)
    elif _is_anthropic_model(model):
        from langchain_anthropic import ChatAnthropic

        llm = ChatAnthropic(model=model, temperature=config.temperature)  # type: ignore[call-arg]
    else:
        msg = f"Unsupported LLM model: {model}"
        raise ValueError(msg)

    response = await llm.ainvoke(formatted_prompt)
    answer = str(response.content)

    logger.info("Generated answer using %s (%d chars)", model, len(answer))
    return {"messages": [AIMessage(content=answer)]}


def _extract_query(state: Any) -> str:
    """Extract the user query from graph state.

    Args:
        state: Graph state with messages list.

    Returns:
        The query string from the last human message.
    """
    # Search for the human message.
    for msg in state.messages:
        if hasattr(msg, "type") and msg.type == "human":
            content: str = msg.content
            return content
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content", ""))
    # Fallback to last message.
    message = state.messages[-1]
    if hasattr(message, "content"):
        fallback: str = message.content
        return fallback
    return str(message)
