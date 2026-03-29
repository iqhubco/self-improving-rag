# ax-index

OpenSearch indexing pipeline for the [legal-rag-bench](https://huggingface.co/datasets/isaacus/legal-rag-bench) Victorian bench book corpus. Loads documents, chunks them, generates embeddings, and bulk-indexes into OpenSearch with kNN vector search.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```
OPENSEARCH_HOST=https://your-opensearch-host
OPENSEARCH_USER=admin
OPENSEARCH_PASS=your-password
OPENAI_API_KEY=sk-...
```

## Scripts

### `index.py` — Full indexing pipeline

Loads the entire corpus (4,876 documents), chunks with `RecursiveCharacterTextSplitter`, embeds with `text-embedding-3-large` (1024 dims), and bulk-indexes into OpenSearch. Recreates the index from scratch.

```bash
python index.py
```

### `reindex.py` — Additive re-indexing

Re-indexes specific missing passages without deleting the existing index. Checks which passages are missing first, then only processes those. Includes post-indexing verification.

```bash
python reindex.py
```

### `dataset.py` — Export QA dataset

Exports the legal-rag-bench QA split to CSV for evaluation.

```bash
python dataset.py
```

### `evaluate.py` — Retrieval recall evaluation

Evaluates retrieval recall@k against the QA dataset by querying a running LangGraph agent.

```bash
python evaluate.py             # recall@10
python evaluate.py --k 1       # recall@1
python evaluate.py --limit 10  # first 10 questions only
```

Requires `langgraph dev` running on port 2024.

## Index Schema

```json
{
  "chunk": "passage text",
  "embedding": [1024-dim float vector],
  "metadata": {
    "source": "1.2-c2-s2",
    "title": "1.2 Excusing Jurors",
    "footnotes": "[^2]: Ibid."
  }
}
```

- **Embedding model**: `text-embedding-3-large` at 1024 dimensions
- **Vector search**: HNSW with cosine similarity via Lucene
- **Source ID format**: `<section>-c<chunk>-s<sub>` (e.g. `7.3.2-c5-s1`)
