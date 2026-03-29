# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A LangGraph RAG agent that answers legal questions against a Victorian bench book indexed in OpenSearch. The graph runs three nodes sequentially: `rewrite_query` → `retrieve` (hybrid BM25 + kNN with RRF) → `call_model` (GPT-4o-mini). All tracing goes to Arize via OpenTelemetry.

## Commands

```bash
# Install
uv sync --dev

# Run (starts LangGraph server + Studio UI)
langgraph dev

# Tests
make test                              # unit tests
make test TEST_FILE=tests/unit_tests/test_configuration.py  # single file
make integration_tests                 # requires running server

# Lint & format
make lint                              # ruff check + ruff format --diff + mypy --strict
make format                            # auto-fix
```

## Architecture

- **Entry point**: `langgraph.json` → `src/agent/__init__.py:graph`
- **Graph definition**: `src/agent/graph.py` — `StateGraph(State)` with nodes `retrieve` and `call_model`
- **Instrumentation**: `src/agent/instrumentation.py` — Arize OTel tracing, imported as side-effect in `__init__.py` before graph
- **State**: dataclass with `messages`, `docs`, and `search_query` fields
- **Retriever**: `OpenSearchRetriever` does parallel BM25 + kNN queries, fuses with RRF, deduplicates by source, and logs embedding spans for Arize drift monitoring

## Environment Variables

Required in `.env`: `OPENAI_API_KEY`, `HOST`, `USERNAME`, `PASSWORD`, `INDEX`
Optional for Arize: `ARIZE_SPACE_ID`, `ARIZE_API_KEY`, `ARIZE_PROJECT_NAME`

## Code Style

- Ruff with pycodestyle, pyflakes, isort, pydocstyle (Google convention), no-print
- mypy `--strict` on all source code
- Tests are exempt from docstring and upgrade rules
- Google-style docstrings required on public functions
