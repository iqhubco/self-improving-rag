# Self-Improving RAG: Design Spec

## Overview

A closed-loop RAG system that autonomously improves its own retrieval and generation quality. The system takes an uploaded corpus, indexes it, evaluates RAG quality using Arize AX, diagnoses failure modes, and applies targeted improvements to both the index pipeline and the LangGraph agent — repeating until metrics converge or a threshold is reached. A real-time dashboard shows the entire process.

**Project type:** Demo/portfolio project. The loop working end-to-end and the dashboard looking impressive take priority over production hardening.

---

## Repository Structure

```
self-improving-rag/
├── orchestrator/        # FastAPI — loop coordination, improvement engine, API
├── index/               # Index Pipeline — parse, chunk, enrich, embed, load
├── agent/               # LangGraph RAG agent — refactored for parameterized config
├── ui/                  # UNCHANGED — existing chat UI for LangGraph agent
├── dashboard/           # NEW — Vite + React SPA for experiment dashboard
└── scripts/
```

Five projects. `ui/` stays as-is (chat interface to the LangGraph agent). `dashboard/` is a new, independent project that talks exclusively to the orchestrator.

---

## Project 1: Index Pipeline (`index/`)

### Structure

```
index/
├── src/index_pipeline/
│   ├── config.py          # IndexPipelineConfig dataclass
│   ├── parser.py          # Raw file → structured text
│   ├── splitter.py        # Parameterized chunking
│   ├── enricher.py        # LLM-powered enrichments
│   ├── embedder.py        # Embedding with model selection
│   └── loader.py          # OpenSearch index creation + bulk load
└── pyproject.toml
```

### Pipeline Flow

```
Raw Files → Parser → Splitter → Enricher → Embedder → OpenSearch Loader
```

**Parser** (`parser.py`): Converts uploaded corpus files into structured documents. Dispatches by file extension:
- **CSV**: reads rows with columns `id, title, text, footnotes` (matching `index/legal-rag-bench-corpus.csv` format). Each row becomes one `ParsedDocument`.
- **PDF**: calls LlamaParse API to extract structured text, splits into `ParsedDocument`s by section/page. Requires `LLAMA_CLOUD_API_KEY` environment variable.

The parser runs once on upload. Its output (structured documents) is stored for reuse across iterations.

**Splitter** (`splitter.py`): Parameterized chunking of parsed text.
- `chunk_size`: default 512, range [128, 2048]
- `chunk_overlap`: default 64, range [0, 512]
- `strategy`: `fixed` | `recursive` | `semantic` | `heading-based`

**Enricher** (`enricher.py`): Optional LLM-powered enrichments per chunk.
- `add_title_prefix`: bool — prepend document/section title
- `add_summary`: bool — 1-sentence summary per chunk
- `add_keywords`: bool — extracted keywords
- `add_hypothetical_questions`: bool — HyDE-style questions this chunk answers

**Embedder** (`embedder.py`): Generates vector embeddings.
- `embedding_model`: default `text-embedding-3-small`, also `text-embedding-3-large`, `cohere-embed-v3`
- `embed_fields`: which fields to embed (body, body+summary, body+questions)
- `dimensionality`: model-dependent, configurable where supported

**Loader** (`loader.py`): Creates a new OpenSearch index per iteration and fronts it with an alias.
- Index name: `{experiment_id}_iter_{n}`
- Alias name: `{experiment_id}_active` — the agent always queries the alias, never the index directly
- After bulk loading, atomically swaps the alias from the old index to the new one (single `_aliases` API call)
- Mapping: `text` (keyword+text), `embedding` (knn_vector), `metadata` (nested), `enrichments` (object)
- Configurable similarity: `cosine` (default), `l2`, `dot_product`

### IndexPipelineConfig

```python
@dataclass
class IndexPipelineConfig:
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
```

The pipeline is a pure function: `run_pipeline(parsed_texts, config, index_name) -> index_name`. `parsed_texts` is a list of structured text documents (output of the parser, loaded from `data/{experiment_id}/parsed/`). The pipeline does not know about experiments or iterations.

---

## Project 2: LangGraph Agent (`agent/`)

### Current State

Two-node graph: `retrieve` (kNN against OpenSearch) → `call_model` (GPT-4o-mini). Hardcoded behavior.

### Refactored Structure

```
agent/src/agent/
├── __init__.py            # unchanged
├── instrumentation.py     # unchanged — Arize OTel tracing
├── config.py              # NEW: AgentConfig dataclass
├── graph.py               # REWRITTEN: dynamic graph from AgentConfig
├── nodes/
│   ├── query_transform.py # rewrite, decompose, HyDE
│   ├── retrieve.py        # OpenSearch query (vector/keyword/hybrid)
│   ├── rerank.py          # cross-encoder reranking
│   ├── generate.py        # LLM call with configurable model + prompt
│   └── self_check.py      # verify answer against context
└── prompts.py             # prompt library (5-6 curated RAG prompts)
```

### AgentConfig

```python
@dataclass
class AgentConfig:
    # Query Transformation
    query_rewrite: bool = False
    query_decompose: bool = False
    hyde: bool = False

    # Retrieval
    retrieval_k: int = 5
    search_type: str = "hybrid"       # vector | keyword | hybrid
    hybrid_alpha: float = 0.5         # 0=keyword, 1=vector
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_k: int = 3

    # Generation
    llm_model: str = "gpt-4o-mini"    # gpt-4o-mini, gpt-4o, gpt-5.4-mini, gpt-5.4, claude-sonnet-4-6, claude-haiku-4-5
    temperature: float = 0.1
    system_prompt: str = "default"    # key into prompt library
    max_context_tokens: int = 4000
    citation_mode: bool = True

    # Self-Check
    self_check: bool = False
```

### Dynamic Graph Construction

`build_graph(agent_config, alias_name)` returns a compiled `StateGraph`. The agent queries the OpenSearch alias (e.g. `{experiment_id}_active`), never the raw index — the loader swaps the alias after each iteration. Optional nodes (query_transform, rerank, self_check) are only added when their config flags are `True`. The LLM model is configurable via LangChain's model abstraction — switching between OpenAI (gpt-4o-mini, gpt-4o, gpt-5.4-mini, gpt-5.4) and Anthropic (claude-sonnet-4-6, claude-haiku-4-5) is a config change. The agent has API keys for both providers.

### Prompt Library (`prompts.py`)

5-6 curated RAG prompts keyed by name: `"default"`, `"citation_focused"`, `"concise"`, `"legal_specialist"`, `"step_by_step"`, `"strict_context_only"`. The improvement engine selects among these by key rather than generating freeform prompts.

---

## Project 3: Orchestrator (`orchestrator/`)

### Structure

```
orchestrator/
├── src/orchestrator/
│   ├── main.py            # FastAPI app + endpoints
│   ├── models.py          # SQLAlchemy: experiments, iterations, metrics
│   ├── schemas.py         # Pydantic request/response schemas
│   ├── database.py        # SQLite setup + session management
│   ├── loop.py            # Main improvement loop (async)
│   ├── evaluation/
│   │   ├── runner.py      # Run agent against test dataset
│   │   └── metrics.py     # Arize AX evaluators + custom recall
│   └── improvement/
│       ├── diagnoser.py   # LLM-powered failure classification
│       └── prescriber.py  # Maps diagnosis to config changes
└── pyproject.toml
```

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/experiments` | Create experiment (upload files + Q&A pairs, domain hint, settings) |
| `GET` | `/experiments` | List all experiments |
| `GET` | `/experiments/{id}` | Full experiment state: status, all iterations, metrics, configs |
| `POST` | `/experiments/{id}/stop` | Stop a running experiment |
| `POST` | `/experiments/{id}/resume` | Resume a stopped experiment |

The UI polls `GET /experiments/{id}` every 5 seconds. This single endpoint returns everything: experiment metadata, all iterations with their configs/metrics/improvement plans, and current status.

### Loop Execution

The improvement loop runs as a FastAPI `BackgroundTasks` task — no Celery/Redis needed for a demo.

```python
async def run_experiment(experiment_id: str):
    experiment = load_experiment(experiment_id)
    index_config = IndexPipelineConfig()
    agent_config = AgentConfig()
    test_data = load_qa_pairs(experiment_id)

    for iteration in range(1, max_iterations + 1):
        # Step 1: Index
        index_name = f"{experiment_id}_iter_{iteration}"
        run_pipeline(experiment.parsed_texts, index_config, index_name)

        # Step 2: Evaluate
        agent = build_graph(agent_config, index_name)
        metrics, failures = run_evaluation(agent, test_data)

        # Step 3: Store
        save_iteration(experiment_id, iteration, index_config, agent_config, metrics)

        # Step 4: Check convergence
        if check_convergence(experiment_id):
            break

        # Step 5: Improve
        improvement_plan = diagnose_and_prescribe(
            index_config, agent_config, metrics, failures,
            get_iteration_history(experiment_id)
        )
        index_config, agent_config = apply_improvements(
            index_config, agent_config, improvement_plan
        )
```

### Evaluation Engine

Lives in `orchestrator/evaluation/`. Uses the **Arize AX experiment framework** (Python SDK v8) rather than a custom eval loop.

**Setup (once per experiment):**
1. On experiment creation, upload Q&A pairs as an Arize dataset via `ArizeClient.datasets.create()` from a pandas DataFrame with columns: `question`, `answer`, `relevant_passage_id` (matching the CSV column names directly)
2. Store the returned `dataset_id` in the experiments table

**Flow (each iteration):**
1. Define a **task function** that takes a `dataset_row`, calls the agent (via LangGraph `/runs/wait` endpoint or direct graph invoke with `dataset_row.get("question")`), and returns the **full agent output dict** (including `docs` with metadata and `messages` with answer) so evaluators can access retrieved chunk info
2. Define **evaluator functions** with signature `fn(output, dataset_row) -> EvaluationResult`:
   - Code evaluators for recall: compare `output["docs"][n]["metadata"]["source"]` against `dataset_row.get("relevant_passage_id")`
   - LLM judge evaluators for hallucination, faithfulness, relevance
   - All evaluators handle missing `docs` key defensively
3. Run via `ArizeClient.experiments.run(name="{experiment_name}_iter_{n}", dataset_id=..., task=..., evaluators=[...])`
4. `experiments.run()` returns `(experiment, experiment_df)` — extract aggregate metrics from `experiment_df`
5. Persist metrics to SQLite

**Experiment naming:** Each iteration creates a uniquely named experiment: `{experiment_name}_iter_{n}` (e.g. `victorian-bench-book_iter_1`). The iteration number is the incrementing postfix ensuring uniqueness.

**Reference implementation:** `/Users/sean/projects/notebooks/lgu/legal-rag-bench.ipynb`

**Metrics (6 total):**

| Metric | Type | Direction |
|---|---|---|
| Hallucination | LLM-as-judge evaluator (EvaluationResult with score + label + explanation) | Lower is better |
| Faithfulness | LLM-as-judge evaluator | Higher is better |
| Answer Relevance | LLM-as-judge evaluator | Higher is better |
| Context Relevance | LLM-as-judge evaluator | Higher is better |
| Recall@1 | Code evaluator (compares retrieved chunk IDs against relevant_passage_id) | Higher is better |
| Recall@5 | Code evaluator | Higher is better |

**Eval LLM:** Fixed `gpt-4o` for LLM judge evaluators. Not tunable by the improvement engine.

### Improvement Engine

Lives in `orchestrator/improvement/`.

**Diagnoser** (`diagnoser.py`): Receives current configs, metrics, and sample failure cases with Arize explanations. Uses Claude Sonnet to classify the primary failure mode:
- Retrieval miss — chunk not found at all
- Ranking miss — chunk found but ranked too low
- Chunking problem — relevant info split across chunks
- Generation error — good context, bad answer
- Query-storage mismatch — query doesn't match how info is stored
- Mixed/unclear

**Prescriber** (`prescriber.py`): Takes diagnosis, produces JSON improvement plan with up to 3 config changes.

**Diagnosis-to-action mapping:**

| Diagnosis | Likely Actions |
|---|---|
| High retrieval miss | Increase overlap, try semantic splitting, enable HyDE questions, switch to hybrid search |
| Ranked poorly | Enable reranker, increase retrieval_k, adjust hybrid_alpha toward vector |
| Info split across chunks | Increase chunk_size, try heading-based splitting |
| Good context, bad answer | Change system_prompt key, enable citation_mode, enable self_check, lower temperature |
| Query-storage mismatch | Enable query_rewrite, enable hyde, add keywords enrichment |
| Mixed | Enable add_summary, increase retrieval_k, enable query_decompose |

**Constraints (hardcoded):**
- Max 3 changes per iteration
- No rollback of changes that showed metric gains
- Convergence: stop if < 2% improvement for 2 consecutive iterations
- Budget ceiling: max N iterations (configurable, default 10)

### Database

SQLite via SQLAlchemy.

```sql
experiments (id, name, status, domain_hint, corpus_path, max_iterations, created_at, completed_at)
iterations (id, experiment_id, iteration_number, index_pipeline_config, agent_config, improvement_plan, started_at, completed_at)
metrics (id, iteration_id, hallucination_rate, faithfulness, recall_at_1, recall_at_5, answer_relevance, context_relevance, raw_results)
```

Q&A pairs stored as JSON in the experiments table. Uploaded files stored on disk at `data/{experiment_id}/corpus/`. Parsed text stored at `data/{experiment_id}/parsed/`.

### File Storage

```
data/
└── {experiment_id}/
    ├── corpus/          # raw uploaded files
    └── parsed/          # parser output (structured text), reused across iterations
```

---

## Project 4: Dashboard (`dashboard/`)

### Tech Stack

- Vite + React + TypeScript (SPA)
- Tailwind CSS
- Recharts for metric sparklines and charts
- Zustand for client state
- React Router for page navigation
- Plain `fetch` polling every 5 seconds

### Pages

#### Upload Page (`/`)
- Drag-and-drop file upload (CSV or PDF — CSV corpus format: `id, title, text, footnotes`; PDFs parsed via LlamaParse)
- Experiment name, domain hint dropdown
- Ground-truth Q&A pairs upload (CSV only — format: `id, question, answer, relevant_passage_id`)
- Settings: max iterations
- "Start Experiment" button → `POST /experiments` → redirect to dashboard

#### Experiment Dashboard (`/experiment/:id`)
- **Status bar:** experiment name, current iteration, status badge (Indexing / Evaluating / Improving / Complete / Stopped), stop button
- **Tab-based layout** with 3 tabs:
  - **Metrics tab:** 6 metric cards in a 3x2 grid. Each card shows: metric name, current value (large number), percent change from baseline, Recharts sparkline showing value across iterations.
  - **Iterations tab:** Expandable accordion list. Each iteration row shows: iteration number, one-line summary, key metrics, duration. Expands to show: diagnosis, config diff (green/red lines), full metric breakdown with before/after values.
  - **Config tab:** Side-by-side JSON view of current IndexPipelineConfig and AgentConfig. Diff highlighting for values changed from previous iteration.
- **Polling:** `useEffect` + `setInterval` calling `GET /experiments/{id}` every 5s, updating Zustand store.

#### History Page (`/history`)
- List of past experiments with: name, domain, iteration count, completion reason, final key metrics (Recall@5, Hallucination, Faithfulness), status badge, date.
- Sortable by date and performance.
- Click to navigate to experiment dashboard.
- "New Experiment" button → navigate to upload page.

---

## Open Decisions (Resolved)

| Question | Decision |
|---|---|
| Prompt template versioning | Library of 5-6 curated prompts, improvement engine selects by key |
| Embedding model switching | Allowed as improvement action, counts toward 3-change budget |
| Test dataset stability | Fixed after upload — the test set is constant, only pipeline/agent change |
| Multi-index comparison | Keep last 3 + best-performing, delete the rest |
| Arize platform integration | Yes — agent instrumented with OpenInference, spans sent to Arize |

---

## Build Order (UI-First)

1. **Dashboard** — full UI with mock/fixture data, establishing the data contract
2. **Orchestrator** — API endpoints + SQLite schema matching the mock data shape
3. **Index Pipeline** — parameterized pipeline, invoked by orchestrator
4. **Agent refactor** — parameterized config, dynamic graph
5. **Evaluation Engine** — Arize AX integration, wired into orchestrator loop
6. **Improvement Engine** — diagnoser + prescriber, closing the loop
7. **Integration** — wire everything together, end-to-end testing
