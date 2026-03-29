# Index Pipeline Design

## Overview

A one-shot Python script that pulls the `isaacus/legal-rag-bench` corpus from HuggingFace, chunks documents using LangChain's `RecursiveCharacterTextSplitter`, embeds them with OpenAI `text-embedding-3-large` (1024 dims), and bulk indexes into an OpenSearch cluster.

## Dataset

- **Source:** `isaacus/legal-rag-bench`, config `corpus`, split `test`
- **Size:** 4,880 documents (legal charge book passages, 10–2,720 chars each)
- **Fields used:** `id`, `title`, `text`, `footnotes`
- **Estimated output:** ~5,000–8,000 chunks after splitting

## Architecture

Single script (`index.py`) with four sequential stages:

```
HuggingFace Dataset → Chunk → Embed → OpenSearch Bulk Index
```

No parallelism, no intermediate storage, no service deployment.

## File Structure

```
ax-index/
├── index.py              # Main pipeline script
├── requirements.txt      # Python dependencies
├── .env                  # API keys and credentials (not committed)
├── .python-version       # 3.13
└── docs/
    └── superpowers/
        └── specs/
            └── 2026-03-24-index-pipeline-design.md
```

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dependencies (`requirements.txt`)

- `datasets` — HuggingFace dataset loading
- `langchain-text-splitters` — `RecursiveCharacterTextSplitter`
- `requests` — HTTP calls to OpenAI and OpenSearch APIs
- `python-dotenv` — load `.env` file

### Environment Variables (`.env`)

```
OPENAI_API_KEY=...
OPENSEARCH_USER=...
OPENSEARCH_PASS=...
```

## Stage 1: Load Dataset

- Use `datasets.load_dataset("isaacus/legal-rag-bench", "corpus", split="test")`
- For each document, concatenate: `title + "\n\n" + text + ("\n\n" + footnotes)` — include footnotes only if the value is not `None` and not empty after stripping whitespace
- Carry `id` and `title` as metadata

## Stage 2: Chunk

- `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " "])`
- Each chunk inherits metadata from its source document: `id` (as `source`)
- `title` is not stored in the index (not in the mapping); it is only used during text concatenation in Stage 1
- Documents shorter than `chunk_size` produce a single chunk

## Stage 3: Embed

- OpenAI `text-embedding-3-large`, 1024 dimensions
- Use `requests.post` to the OpenAI embeddings API (matching sample code pattern)
- Batch texts in groups of 50 per API call (conservative to stay within token limits — chunks are up to 1000 chars each)
- Retry on rate limit errors (HTTP 429) with exponential backoff: initial delay 1s, multiplier 2x, max 3 retries

## Stage 4: Index into OpenSearch

### Index Creation

If `workshop-index` does not exist, create it with this mapping:

```json
{
  "settings": {
    "index.knn": true
  },
  "mappings": {
    "properties": {
      "chunk": { "type": "text" },
      "embedding": {
        "type": "knn_vector",
        "dimension": 1024,
        "method": {
          "engine": "lucene",
          "space_type": "cosinesimil",
          "name": "hnsw",
          "parameters": {}
        }
      },
      "metadata": {
        "type": "object",
        "properties": {
          "source": { "type": "keyword" }
        }
      }
    }
  }
}
```

### Index Management

Before indexing, delete `workshop-index` if it already exists, then recreate it. This ensures idempotent reruns without duplicate documents.

### Bulk Indexing

- Use OpenSearch `_bulk` API in NDJSON format (alternating action/metadata and source lines)
- Batch documents in groups of 100
- Each pair of lines in the bulk request:
  ```
  {"index": {"_index": "workshop-index"}}
  {"chunk": "<chunk text>", "embedding": [<1024 floats>], "metadata": {"source": "<document id>"}}
  ```
- Terminate bulk body with a trailing newline
- Use basic auth credentials from environment variables
- Pass `verify=False` for TLS (self-signed cert on managed cluster) — print a warning about this

### OpenSearch Connection

- Host: `https://opensearch.iqhub.co`
- Auth: basic auth from `OPENSEARCH_USER` / `OPENSEARCH_PASS` env vars
- Index: `workshop-index`

## Progress Output

Print progress to stdout:
- Number of documents loaded
- Number of chunks created
- Embedding progress (batch N of M)
- Indexing progress (batch N of M)
- Final summary: total chunks indexed

## Error Handling

- Fail fast on dataset load errors
- Retry on OpenAI 429 (rate limit) with exponential backoff: initial delay 1s, multiplier 2x, max 3 retries
- Log and continue on individual bulk index batch failures (matching sample code pattern)
- No partial state recovery — rerun from scratch if it fails

## What This Is NOT

- Not a service or Lambda — just a local script
- Not reusable for other datasets without code changes
- Not handling PDF parsing (dataset is pre-extracted text)
- No evaluation or query functionality (that's the Legal RAG Bench eval code)
