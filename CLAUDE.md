# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A self-improving RAG system for legal questions against a Victorian bench book. The repo is a monorepo with two main applications and supporting automation scripts.

## Repository Structure

- **`agent/`** — Python LangGraph RAG agent (OpenSearch retriever + GPT-4o-mini). Has its own venv, pyproject.toml, and CLAUDE.md with detailed agent-specific guidance.
- **`ui/`** — Next.js 16 chat UI (React 19, TypeScript, @assistant-ui/react, Tailwind CSS 4, shadcn/ui, Zustand). Proxies requests to the LangGraph backend.
- **`scripts/ralph/`** — Autonomous coding agent scripts (ralph.sh + PRD-driven workflow).
- **`skills/`** — Skill definitions for the Ralph autonomous agent (PRD generation, story execution).

## Commands

### Agent (Python) — run from `agent/`

```bash
uv sync --dev                          # install dependencies
langgraph dev                          # start LangGraph server + Studio UI
make test                              # unit tests
make test TEST_FILE=tests/unit_tests/test_configuration.py  # single file
make integration_tests                 # requires running server
make lint                              # ruff check + ruff format --diff + mypy --strict
make format                            # auto-fix
```

### UI (Next.js) — run from `ui/`

```bash
npm install                            # install dependencies
npm run dev                            # dev server (Turbopack, localhost:3000)
npm run build                          # production build
npm run lint                           # ESLint
npm run prettier                       # check formatting
npm run prettier:fix                   # auto-fix formatting
```

## Architecture

### Agent Pipeline

`langgraph.json` → `src/agent/__init__.py:graph` (imports instrumentation as side-effect first, then the graph).

The graph (`src/agent/graph.py`) is a `StateGraph(State)` with two nodes in sequence:
1. **retrieve** — `OpenSearchRetriever` does async kNN search against OpenSearch using `text-embedding-3-large` (1024 dims), returns top-k documents
2. **call_model** — Feeds retrieved context into a RAG prompt, answered by GPT-4o-mini

State is a dataclass with `messages` (conversation), `docs` (retrieved documents).

Tracing: `src/agent/instrumentation.py` registers Arize OTel tracing via `arize.otel.register` + `LangChainInstrumentor`.

### UI

Next.js App Router. `app/assistant.tsx` is the main chat component using `@assistant-ui/react` with LangGraph runtime. `app/api/[..._path]/route.ts` proxies API calls to the LangGraph backend. State management via Zustand.

## Environment Variables

### Agent (`agent/.env`)
Required: `OPENAI_API_KEY`, `HOST`, `USERNAME`, `PASSWORD`, `INDEX`
Optional: `ARIZE_SPACE_ID`, `ARIZE_API_KEY`, `ARIZE_PROJECT_NAME`

### UI (`ui/.env`)
Required: `LANGCHAIN_API_KEY`, `LANGGRAPH_API_URL`, `NEXT_PUBLIC_LANGGRAPH_ASSISTANT_ID`

## Code Style

### Agent (Python)
- Ruff: pycodestyle, pyflakes, isort, pydocstyle (Google convention), no-print
- mypy `--strict` on all source code
- Google-style docstrings on public functions
- Tests exempt from docstring and upgrade rules

### UI (TypeScript)
- ESLint via next lint
- Prettier with tailwindcss plugin

## Smoke Test

Run the end-to-end smoke test to verify the full orchestrator pipeline (indexing, evaluation, improvement loop):

```bash
# Single iteration (quick validation)
python scripts/smoke_test.py

# Multiple iterations (validates improvement loop)
python scripts/smoke_test.py --iterations 3
```

The script starts the orchestrator on a random port, creates an experiment with the legal-rag-bench corpus and QA data from `index/`, polls until completion (10 min timeout), and prints final metrics. Results are saved to `scripts/smoke_test_results.json`.

Requires: orchestrator dependencies installed (`cd orchestrator && uv sync`), plus all env vars in `orchestrator/.env` and `agent/.env`.

## Ralph Autonomous Agent

The `scripts/ralph/` workflow drives PRD-based iterative development: reads a `prd.json`, picks the highest-priority failing user story, implements it, runs quality checks, commits, and updates progress. See `scripts/ralph/CLAUDE.md` for the full protocol.
