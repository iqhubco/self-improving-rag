"""New LangGraph Agent.

This module defines a custom graph.
"""

import os

if os.getenv("ARIZE_SPACE_ID") and os.getenv("ARIZE_API_KEY"):
    import agent.instrumentation  # noqa: F401 — initialize Arize tracing

from agent.graph import graph

__all__ = ["graph"]
