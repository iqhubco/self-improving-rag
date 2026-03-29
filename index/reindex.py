"""Additive re-indexing of missing passages into OpenSearch.

Loads only the corpus documents matching the 38 missing source IDs,
chunks/embeds them, and indexes them without deleting the existing index.
"""

import os
import json
import time
import warnings

import requests
from datasets import load_dataset
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

INDEX_NAME = "workshop-index-2"
OPENSEARCH_HOST = os.environ["OPENSEARCH_HOST"]
OPENSEARCH_USER = os.environ["OPENSEARCH_USER"]
OPENSEARCH_PASS = os.environ["OPENSEARCH_PASS"]
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_BATCH_SIZE = 50
BULK_BATCH_SIZE = 100

MISSING_SOURCE_IDS = [
    "1.5-c6-s1",
    "2.1-c1-s1",
    "2.3.3-c2-s1",
    "2.5-c1-s1",
    "3.6-c1-s1",
    "3.6-c2-s1",
    "4.2-c3-s1",
    "4.6-c3-s5",
    "4.6-c4-s1",
    "4.11-c8-s1",
    "4.12.2-c1-s2",
    "4.13.2-c4-s2",
    "4.16-c1-s1",
    "4.18-c2-s1",
    "4.23-c2-s1",
    "5.1-c2-s1",
    "5.9-c1-s2",
    "6.2-c9-s1",
    "7.1.1-c3-s1",
    "7.1.1-c6-s2",
    "7.2.1-c2-s1",
    "7.2.1A-c3-s1",
    "7.2.5-c3-s8",
    "7.2.5-c8-s1",
    "7.2.6-c5-s5",
    "7.3.1.2-c4-s10",
    "7.3.1.2-c8-s6",
    "7.3.1.7-c1-s1",
    "7.3.2-c3-s1",
    "7.3.2-c5-s1",
    "7.3.13.5-c4-s6",
    "7.4.9-c5-s2",
    "7.4.12-c2-s5",
    "7.4.17-c4-s1",
    "7.5.10-c2-s1",
    "7.5.15-c3-s1",
    "7.5.15-c4-s2",
    "7.5.18-c2-s1",
]


def load_missing_documents():
    """Load only corpus documents matching the missing source IDs."""
    ds = load_dataset("isaacus/legal-rag-bench", "corpus", split="test")
    missing_set = set(MISSING_SOURCE_IDS)
    documents = []
    for row in ds:
        if row["id"] not in missing_set:
            continue
        text = row["title"] + "\n\n" + row["text"]
        footnotes = row.get("footnotes")
        if footnotes and footnotes.strip():
            text += "\n\n" + footnotes
        documents.append({
            "text": text,
            "metadata": {
                "source": row["id"],
                "title": row["title"],
                "footnotes": footnotes if footnotes and footnotes.strip() else "",
            },
        })
    found_ids = {d["metadata"]["source"] for d in documents}
    missing_from_corpus = missing_set - found_ids
    if missing_from_corpus:
        print(f"WARNING: {len(missing_from_corpus)} IDs not found in corpus: {missing_from_corpus}")
    print(f"Loaded {len(documents)} missing documents (of {len(MISSING_SOURCE_IDS)} expected)")
    return documents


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


def generate_embeddings(texts):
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


def bulk_index(chunks):
    auth = (OPENSEARCH_USER, OPENSEARCH_PASS)
    total_batches = (len(chunks) + BULK_BATCH_SIZE - 1) // BULK_BATCH_SIZE
    failed_chunks = []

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

        success = False
        for attempt in range(3):
            try:
                response = requests.post(
                    f"{OPENSEARCH_HOST}/_bulk",
                    headers={"Content-Type": "application/x-ndjson"},
                    data=bulk_body,
                    auth=auth,
                    verify=False,
                )
                if response.status_code >= 400:
                    print(f"  Error in batch {batch_num} (attempt {attempt + 1}): {response.status_code}")
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                        continue
                else:
                    result = response.json()
                    if result.get("errors"):
                        for item in result["items"]:
                            if "error" in item.get("index", {}):
                                print(f"  Doc error: {item['index']['error']}")
                    success = True
                    break
            except Exception as e:
                print(f"  Exception in batch {batch_num} (attempt {attempt + 1}): {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue

        if not success:
            print(f"  FAILED batch {batch_num} after 3 attempts")
            failed_chunks.extend(batch)

        print(f"  Indexed batch {batch_num}/{total_batches}")

    if failed_chunks:
        print(f"WARNING: {len(failed_chunks)} chunks failed to index")
    print(f"Bulk indexing complete: {len(chunks) - len(failed_chunks)}/{len(chunks)} chunks indexed")
    return failed_chunks


def verify_sources(source_ids):
    """Check which source IDs are present in the index."""
    auth = (OPENSEARCH_USER, OPENSEARCH_PASS)
    missing = []
    found = []
    for source_id in source_ids:
        response = requests.post(
            f"{OPENSEARCH_HOST}/{INDEX_NAME}/_search",
            headers={"Content-Type": "application/json"},
            json={
                "query": {"term": {"metadata.source": source_id}},
                "size": 1,
            },
            auth=auth,
            verify=False,
        )
        response.raise_for_status()
        hits = response.json()["hits"]["total"]["value"]
        if hits == 0:
            missing.append(source_id)
        else:
            found.append(source_id)
    return found, missing


def main():
    warnings.filterwarnings("ignore", message="Unverified HTTPS request")
    print("Warning: TLS verification disabled for OpenSearch connection\n")

    print("=== Re-index Missing Passages ===\n")

    print("Stage 0: Checking which passages are missing from index...")
    found, missing = verify_sources(MISSING_SOURCE_IDS)
    print(f"  Already indexed: {len(found)}")
    print(f"  Missing: {len(missing)}")

    if not missing:
        print("\nAll passages already present. Nothing to do.")
        return

    print(f"\nWill re-index {len(missing)} missing passages:")
    for sid in missing:
        print(f"  - {sid}")

    print("\nStage 1: Loading missing documents from corpus...")
    documents = load_missing_documents()

    # Filter to only truly missing ones
    missing_set = set(missing)
    documents = [d for d in documents if d["metadata"]["source"] in missing_set]
    print(f"  Filtered to {len(documents)} documents for missing IDs")

    print("\nStage 2: Chunking documents...")
    chunks = chunk_documents(documents)

    print("\nStage 3: Embedding chunks...")
    chunks = embed_chunks(chunks)

    print("\nStage 4: Indexing into OpenSearch (additive, no deletion)...")
    failed = bulk_index(chunks)

    print("\nStage 5: Verification...")
    found, still_missing = verify_sources(MISSING_SOURCE_IDS)
    print(f"  Verified present: {len(found)}/{len(MISSING_SOURCE_IDS)}")
    if still_missing:
        print(f"  STILL MISSING: {still_missing}")
    else:
        print("  All 38 passages verified present!")

    print("\n=== Done! ===")


if __name__ == "__main__":
    main()
