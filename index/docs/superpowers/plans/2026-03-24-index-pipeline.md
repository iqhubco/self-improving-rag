# Index Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a one-shot Python script that loads the `isaacus/legal-rag-bench` corpus, chunks it, embeds it with OpenAI, and bulk indexes into OpenSearch.

**Architecture:** Single `index.py` script with four sequential stages — load, chunk, embed, index. All config via environment variables loaded from `.env`.

**Tech Stack:** Python 3.13+, HuggingFace `datasets`, LangChain `RecursiveCharacterTextSplitter`, OpenAI Embeddings API (via `requests`), OpenSearch `_bulk` API (via `requests`).

**Spec:** `docs/superpowers/specs/2026-03-24-index-pipeline-design.md`

---

## File Structure

```
ax-index/
├── index.py              # Main pipeline script (all four stages)
├── requirements.txt      # Python dependencies
├── .env                  # API keys and credentials (not committed)
├── .python-version       # 3.13
├── .gitignore            # Ignore .env, .venv, __pycache__
```

---

### Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.python-version`
- Create: `.gitignore`
- Create: `.env` (template, not committed)

- [ ] **Step 1: Create `requirements.txt`**

```
datasets
langchain-text-splitters
requests
python-dotenv
```

- [ ] **Step 2: Create `.python-version`**

```
3.13
```

- [ ] **Step 3: Create `.gitignore`**

```
.env
.venv/
__pycache__/
*.pyc
```

- [ ] **Step 4: Create `.env` template**

```
OPENAI_API_KEY=
OPENSEARCH_USER=
OPENSEARCH_PASS=
```

- [ ] **Step 5: Set up virtual environment and install dependencies**

Run:
```bash
cd /Users/sean/projects/ax-index
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Expected: All packages install successfully.

- [ ] **Step 6: Initialize git repo and commit scaffolding**

Run:
```bash
git init
git add requirements.txt .python-version .gitignore
git commit -m "chore: project scaffolding with dependencies and gitignore"
```

---

### Task 2: Dataset Loading (Stage 1)

**Files:**
- Create: `index.py`

- [ ] **Step 1: Write `index.py` with dataset loading and document preparation**

Create `index.py` with:
- Imports: `os`, `datasets`, `dotenv`
- Load `.env` with `load_dotenv()`
- Constants: `INDEX_NAME`, `OPENSEARCH_HOST`, env var reads
- `load_documents()` function that:
  - Calls `datasets.load_dataset("isaacus/legal-rag-bench", "corpus", split="test")`
  - For each row, concatenates `title + "\n\n" + text`, appending `"\n\n" + footnotes` only if footnotes is not `None` and `footnotes.strip()` is non-empty
  - Returns a list of dicts: `{"text": <concatenated>, "metadata": {"source": row["id"]}}`
  - Prints count of documents loaded

```python
import os
import json
import time
import warnings

import requests
from datasets import load_dataset
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Config
INDEX_NAME = "workshop-index"
OPENSEARCH_HOST = "https://opensearch.iqhub.co"
OPENSEARCH_USER = os.environ["OPENSEARCH_USER"]
OPENSEARCH_PASS = os.environ["OPENSEARCH_PASS"]
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_BATCH_SIZE = 50
BULK_BATCH_SIZE = 100


def load_documents():
    ds = load_dataset("isaacus/legal-rag-bench", "corpus", split="test")
    documents = []
    for row in ds:
        text = row["title"] + "\n\n" + row["text"]
        footnotes = row.get("footnotes")
        if footnotes and footnotes.strip():
            text += "\n\n" + footnotes
        documents.append({
            "text": text,
            "metadata": {"source": row["id"]},
        })
    print(f"Loaded {len(documents)} documents")
    return documents
```

- [ ] **Step 2: Test dataset loading**

Run:
```bash
source .venv/bin/activate
python -c "from index import load_documents; docs = load_documents(); print(docs[0]['text'][:200]); print(docs[0]['metadata'])"
```

Expected: Prints ~4,880 documents loaded, shows first document text and metadata.

- [ ] **Step 3: Commit**

```bash
git add index.py
git commit -m "feat: add dataset loading from HuggingFace legal-rag-bench"
```

---

### Task 3: Chunking (Stage 2)

**Files:**
- Modify: `index.py`

- [ ] **Step 1: Add `chunk_documents()` function to `index.py`**

Append after `load_documents()`:

```python
def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " "],
    )
    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["text"])
        for split in splits:
            chunks.append({
                "chunk": split,
                "metadata": doc["metadata"],
            })
    print(f"Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks
```

- [ ] **Step 2: Test chunking**

Run:
```bash
source .venv/bin/activate
python -c "
from index import load_documents, chunk_documents
docs = load_documents()
chunks = chunk_documents(docs)
print(f'First chunk length: {len(chunks[0][\"chunk\"])}')
print(f'First chunk metadata: {chunks[0][\"metadata\"]}')
print(f'First chunk preview: {chunks[0][\"chunk\"][:100]}')
"
```

Expected: ~5,000–8,000 chunks created. Each chunk ≤1000 chars with metadata.

- [ ] **Step 3: Commit**

```bash
git add index.py
git commit -m "feat: add document chunking with RecursiveCharacterTextSplitter"
```

---

### Task 4: Embedding (Stage 3)

**Files:**
- Modify: `index.py`

- [ ] **Step 1: Add `generate_embeddings()` function to `index.py`**

Append after `chunk_documents()`:

```python
def generate_embeddings(texts):
    """Embed a single batch of texts. Returns list of embedding vectors."""
    response = requests.post(
        "https://api.openai.com/v1/embeddings",
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "text-embedding-3-large",
            "input": texts,
            "dimensions": 1024,
        },
    )
    response.raise_for_status()
    data = response.json()["data"]
    return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]


def embed_chunks(chunks):
    """Embed all chunks in batches with retry on rate limits."""
    total_batches = (len(chunks) + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE
    for i in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[i : i + EMBEDDING_BATCH_SIZE]
        texts = [c["chunk"] for c in batch]
        batch_num = i // EMBEDDING_BATCH_SIZE + 1

        retries = 0
        while True:
            try:
                embeddings = generate_embeddings(texts)
                break
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429 and retries < 3:
                    delay = (2 ** retries) * 1
                    print(f"  Rate limited, retrying in {delay}s...")
                    time.sleep(delay)
                    retries += 1
                else:
                    raise

        for j, embedding in enumerate(embeddings):
            chunks[i + j]["embedding"] = embedding

        print(f"  Embedded batch {batch_num}/{total_batches}")

    print(f"Embedded {len(chunks)} chunks")
    return chunks
```

- [ ] **Step 2: Test embedding with a small sample**

Run (requires `OPENAI_API_KEY` in `.env`):
```bash
source .venv/bin/activate
python -c "
from index import generate_embeddings
embs = generate_embeddings(['hello world', 'test document'])
print(f'Got {len(embs)} embeddings, dimension: {len(embs[0])}')
"
```

Expected: 2 embeddings, dimension 1024.

- [ ] **Step 3: Commit**

```bash
git add index.py
git commit -m "feat: add OpenAI embedding generation with batching and retry"
```

---

### Task 5: OpenSearch Indexing (Stage 4)

**Files:**
- Modify: `index.py`

- [ ] **Step 1: Add OpenSearch functions to `index.py`**

Append after `embed_chunks()`:

```python
def create_index():
    """Delete and recreate the workshop index."""
    auth = (OPENSEARCH_USER, OPENSEARCH_PASS)

    # Delete index if it exists (404 is expected and harmless)
    delete_resp = requests.delete(
        f"{OPENSEARCH_HOST}/{INDEX_NAME}",
        auth=auth,
        verify=False,
    )
    if delete_resp.status_code not in (200, 404):
        delete_resp.raise_for_status()

    # Create index with mapping
    mapping = {
        "settings": {"index.knn": True},
        "mappings": {
            "properties": {
                "chunk": {"type": "text"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": 1024,
                    "method": {
                        "engine": "lucene",
                        "space_type": "cosinesimil",
                        "name": "hnsw",
                        "parameters": {},
                    },
                },
                "metadata": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "keyword"},
                    },
                },
            }
        },
    }

    response = requests.put(
        f"{OPENSEARCH_HOST}/{INDEX_NAME}",
        headers={"Content-Type": "application/json"},
        json=mapping,
        auth=auth,
        verify=False,
    )
    response.raise_for_status()
    print(f"Created index '{INDEX_NAME}'")


def bulk_index(chunks):
    """Bulk index chunks into OpenSearch."""
    auth = (OPENSEARCH_USER, OPENSEARCH_PASS)
    total_batches = (len(chunks) + BULK_BATCH_SIZE - 1) // BULK_BATCH_SIZE

    for i in range(0, len(chunks), BULK_BATCH_SIZE):
        batch = chunks[i : i + BULK_BATCH_SIZE]
        batch_num = i // BULK_BATCH_SIZE + 1

        bulk_data = []
        for chunk in batch:
            action = {"index": {"_index": INDEX_NAME}}
            doc = {
                "chunk": chunk["chunk"],
                "embedding": chunk["embedding"],
                "metadata": chunk["metadata"],
            }
            bulk_data.append(json.dumps(action))
            bulk_data.append(json.dumps(doc))

        bulk_body = "\n".join(bulk_data) + "\n"

        try:
            response = requests.post(
                f"{OPENSEARCH_HOST}/_bulk",
                headers={"Content-Type": "application/x-ndjson"},
                data=bulk_body,
                auth=auth,
                verify=False,
            )
            if response.status_code >= 400:
                print(f"  Error in batch {batch_num}: {response.text}")
            else:
                result = response.json()
                if result.get("errors"):
                    for item in result["items"]:
                        if "error" in item.get("index", {}):
                            print(f"  Doc error: {item['index']['error']}")
        except Exception as e:
            print(f"  Exception in batch {batch_num}: {e}")

        print(f"  Indexed batch {batch_num}/{total_batches}")

    print(f"Bulk indexing complete: {len(chunks)} chunks indexed")
```

- [ ] **Step 2: Commit**

```bash
git add index.py
git commit -m "feat: add OpenSearch index creation and bulk indexing"
```

---

### Task 6: Main Entrypoint and End-to-End Run

**Files:**
- Modify: `index.py`

- [ ] **Step 1: Add `main()` function to `index.py`**

Append at end of file:

```python
def main():
    # Suppress InsecureRequestWarning for all OpenSearch requests
    warnings.filterwarnings("ignore", message="Unverified HTTPS request")
    print("Warning: TLS verification disabled for OpenSearch connection\n")

    print("=== Index Pipeline ===\n")

    print("Stage 1: Loading dataset...")
    documents = load_documents()

    print("\nStage 2: Chunking documents...")
    chunks = chunk_documents(documents)

    print("\nStage 3: Embedding chunks...")
    chunks = embed_chunks(chunks)

    print("\nStage 4: Indexing into OpenSearch...")
    create_index()
    bulk_index(chunks)

    print(f"\n=== Done! {len(chunks)} chunks indexed into '{INDEX_NAME}' ===")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the full pipeline**

Run (requires `.env` populated with real credentials):
```bash
source .venv/bin/activate
python index.py
```

Expected output:
```
=== Index Pipeline ===

Stage 1: Loading dataset...
Loaded 4880 documents

Stage 2: Chunking documents...
Created ~XXXX chunks from 4880 documents

Stage 3: Embedding chunks...
  Embedded batch 1/XXX
  ...
Embedded XXXX chunks

Stage 4: Indexing into OpenSearch...
Warning: TLS verification disabled for OpenSearch connection
Created index 'workshop-index'
  Indexed batch 1/XXX
  ...
Bulk indexing complete: XXXX chunks indexed

=== Done! XXXX chunks indexed into 'workshop-index' ===
```

- [ ] **Step 3: Verify index in OpenSearch**

Run:
```bash
curl -k -u "$OPENSEARCH_USER:$OPENSEARCH_PASS" "https://opensearch.iqhub.co/workshop-index/_count" 2>/dev/null | python -m json.tool
```

Expected: `"count"` matches the number of chunks indexed.

- [ ] **Step 4: Commit**

```bash
git add index.py
git commit -m "feat: add main entrypoint, pipeline complete"
```
