"""Self-check node that verifies answer claims against retrieved context."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import aiohttp
from langchain_core.messages import AIMessage

from agent.config import AgentConfig

logger = logging.getLogger(__name__)

_VERIFY_SYSTEM_PROMPT = (
    "You are a factual verification assistant. You will be given a context "
    "and an answer. Your job is to check whether EVERY claim in the answer "
    "is supported by the context.\n\n"
    "Respond with a JSON object:\n"
    '{"supported": true/false, "unsupported_claims": ["claim1", ...]}\n\n'
    "If all claims are supported, set supported=true and unsupported_claims=[].\n"
    "If any claim is not supported by the context, set supported=false and "
    "list the unsupported claims."
)

_REGENERATE_SYSTEM_PROMPT = (
    "You are an AI assistant. Answer the question using ONLY the provided "
    "context. Do NOT include any information not directly stated in the "
    "context. If the context does not contain enough information, say so "
    "explicitly.\n\n"
    "Context:\n{context}\n\n"
    "Question:\n{query}"
)


async def _llm_call(system_prompt: str, user_prompt: str) -> str:
    """Call OpenAI chat API and return the assistant message content.

    Args:
        system_prompt: System message for the LLM.
        user_prompt: User message for the LLM.

    Returns:
        The assistant's response text.
    """
    async with aiohttp.ClientSession() as session:
        async with session.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o-mini",
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            data = await resp.json()
            content: str = data["choices"][0]["message"]["content"]
            return content


async def self_check(
    state: Any,
    config: AgentConfig,
) -> dict[str, Any]:
    """Verify answer claims are supported by retrieved context.

    When config.self_check is False, acts as a no-op and returns
    an empty dict. When enabled, verifies the last AI message against
    the retrieved documents, and regenerates with a stricter prompt
    if unsupported claims are found.

    Args:
        state: Graph state with messages and docs.
        config: Agent configuration controlling self-check behavior.

    Returns:
        Dict with 'messages' key if answer was regenerated, or empty dict.
    """
    if not config.self_check:
        logger.info("Self-check disabled, skipping")
        return {}

    # Get the generated answer from the last AI message.
    answer = ""
    for msg in reversed(state.messages):
        if isinstance(msg, AIMessage):
            answer = str(msg.content)
            break
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            answer = str(msg.get("content", ""))
            break

    if not answer:
        logger.warning("No AI message found to self-check")
        return {}

    # Build context from retrieved docs.
    context = "\n\n".join(
        doc.page_content for doc in state.docs if hasattr(doc, "page_content")
    )

    if not context:
        logger.warning("No context available for self-check")
        return {}

    # Verify claims.
    verify_prompt = f"Context:\n{context}\n\nAnswer to verify:\n{answer}"

    verification_raw = await _llm_call(_VERIFY_SYSTEM_PROMPT, verify_prompt)
    try:
        verification = json.loads(verification_raw)
    except json.JSONDecodeError:
        logger.warning("Failed to parse verification response, skipping")
        return {}

    supported: bool = verification.get("supported", True)
    unsupported: list[str] = verification.get("unsupported_claims", [])

    if supported:
        logger.info("Self-check passed: all claims supported")
        return {}

    logger.warning(
        "Self-check failed: %d unsupported claims: %s",
        len(unsupported),
        unsupported,
    )

    # Regenerate with stricter prompt.
    query = _extract_query(state)
    strict_prompt = _REGENERATE_SYSTEM_PROMPT.format(context=context, query=query)
    regenerated = await _llm_call(
        strict_prompt,
        query,
    )

    logger.info("Regenerated answer after self-check failure")
    return {"messages": [AIMessage(content=regenerated)]}


def _extract_query(state: Any) -> str:
    """Extract the user query from graph state.

    Args:
        state: Graph state with messages list.

    Returns:
        The query string from the last message.
    """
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
