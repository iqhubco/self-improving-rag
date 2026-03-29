"""Arize AX tracing instrumentation for the LangGraph agent."""

import logging
import os

logger = logging.getLogger(__name__)

tracer_provider = None

_space_id = os.getenv("ARIZE_SPACE_ID")
_api_key = os.getenv("ARIZE_API_KEY")

if _space_id and _api_key:
    from arize.otel import register
    from openinference.instrumentation.langchain import LangChainInstrumentor

    tracer_provider = register(
        space_id=_space_id,
        api_key=_api_key,
        project_name=os.getenv("ARIZE_PROJECT_NAME", "ralphton-sean"),
    )

    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
else:
    logger.warning(
        "Arize tracing disabled: ARIZE_SPACE_ID and ARIZE_API_KEY must both be set"
    )
