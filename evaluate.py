#!/usr/bin/env python3
"""RAG evaluation script - queries OpenSearch and computes retrieval metrics.

Runs each question from a QA dataset against an OpenSearch alias using
hybrid search (BM25 + kNN with RRF), then computes Recall@1/3/5 and MRR.
"""

import argparse
import csv
import json
import os
import sys
from typing import Any

from openai import OpenAI

_openai_client: OpenAI | None = None


def _get_openai_client() -> OpenAI:
    """Get or create a shared OpenAI client."""
    global _openai_client  # noqa: PLW0603
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


def _generate_embedding(text: str) -> list[float]:
    """Generate embedding via OpenAI text-embedding-3-large (1024 dims)."""
    client = _get_openai_client()
    resp = client.embeddings.create(
        model="text-embedding-3-large",
        input=text,
        dimensions=1024,
    )
    return resp.data[0].embedding


def _rrf_fuse(
    knn_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    k: int = 60,
    knn_weight: float = 1.5,
    bm25_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """Fuse two result lists using weighted Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    hit_map: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(knn_hits):
        doc_id: str = hit["_id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + knn_weight / (k + rank + 1)
        hit_map[doc_id] = hit

    for rank, hit in enumerate(bm25_hits):
        doc_id = hit["_id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + bm25_weight / (k + rank + 1)
        if doc_id not in hit_map:
            hit_map[doc_id] = hit

    sorted_ids = sorted(scores, key=lambda d: scores[d], reverse=True)
    return [hit_map[doc_id] for doc_id in sorted_ids]


def _hybrid_search(
    client: Any, alias: str, query: str, embedding: list[float], top_k: int = 10
) -> list[dict[str, Any]]:
    """Run hybrid BM25 + kNN search, fuse with RRF, deduplicate by source."""
    knn_body: dict[str, Any] = {
        "size": 50,
        "query": {"knn": {"embedding": {"vector": embedding, "k": 50}}},
    }
    bm25_body: dict[str, Any] = {
        "size": 30,
        "query": {
            "multi_match": {
                "query": query,
                "fields": [
                    "chunk^1.0",
                    "metadata.title^2.0",
                    "metadata.footnotes^0.5",
                ],
                "type": "best_fields",
            }
        },
    }

    knn_resp = client.search(index=alias, body=knn_body)
    bm25_resp = client.search(index=alias, body=bm25_body)

    fused = _rrf_fuse(knn_resp["hits"]["hits"], bm25_resp["hits"]["hits"])

    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    for hit in fused:
        source = hit["_source"].get("metadata", {}).get("source", "")
        if source and source in seen:
            continue
        if source:
            seen.add(source)
        results.append(hit)
        if len(results) >= top_k:
            break

    return results


def _load_dataset(path: str) -> list[dict[str, str]]:
    """Load QA dataset from JSON or CSV file."""
    if path.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    elif path.endswith(".csv"):
        with open(path) as f:
            return list(csv.DictReader(f))
    else:
        print(f"Error: unsupported file format: {path}", file=sys.stderr)
        sys.exit(1)


def _load_env() -> None:
    """Load environment variables from agent/.env if present."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent", ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def evaluate(
    alias: str, dataset_path: str, output_path: str
) -> dict[str, Any]:
    """Run retrieval evaluation and return metrics dict."""
    from opensearchpy import OpenSearch

    qa_pairs = _load_dataset(dataset_path)
    total = len(qa_pairs)

    client = OpenSearch(
        hosts=[{"host": os.environ["HOST"], "port": 443}],
        http_auth=(os.environ["USERNAME"], os.environ["PASSWORD"]),
        use_ssl=True,
        verify_certs=True,
    )

    recall_at_1 = 0
    recall_at_3 = 0
    recall_at_5 = 0
    mrr_sum = 0.0
    details: list[dict[str, Any]] = []

    try:
        for i, qa in enumerate(qa_pairs):
            question = qa["question"]
            relevant_id = qa["relevant_passage_id"]

            embedding = _generate_embedding(question)
            results = _hybrid_search(client, alias, question, embedding)

            sources = [
                hit["_source"].get("metadata", {}).get("source", "")
                for hit in results
            ]

            hit_1 = relevant_id in sources[:1]
            hit_3 = relevant_id in sources[:3]
            hit_5 = relevant_id in sources[:5]

            if hit_1:
                recall_at_1 += 1
            if hit_3:
                recall_at_3 += 1
            if hit_5:
                recall_at_5 += 1

            rr = 0.0
            for rank, source in enumerate(sources):
                if source == relevant_id:
                    rr = 1.0 / (rank + 1)
                    break
            mrr_sum += rr

            details.append({
                "id": qa.get("id", str(i)),
                "question": question,
                "relevant_passage_id": relevant_id,
                "retrieved_sources": sources[:5],
                "hit_at_1": hit_1,
                "hit_at_3": hit_3,
                "hit_at_5": hit_5,
                "reciprocal_rank": rr,
            })

            status = "\u2713" if hit_5 else "\u2717"
            print(f"  [{i+1}/{total}] {status} {question[:70]}...")
    finally:
        client.close()

    metrics: dict[str, Any] = {
        "recall_at_1": recall_at_1 / total,
        "recall_at_3": recall_at_3 / total,
        "recall_at_5": recall_at_5 / total,
        "mrr": mrr_sum / total,
        "hit_rate_at_1": recall_at_1 / total,
        "hit_rate_at_3": recall_at_3 / total,
        "total_questions": total,
    }

    output = {"metrics": metrics, "details": details}
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    return metrics


def main() -> None:
    """Entry point for the evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval quality")
    parser.add_argument("--alias", required=True, help="OpenSearch alias to query")
    parser.add_argument(
        "--dataset", required=True, help="Path to QA dataset (JSON or CSV)"
    )
    parser.add_argument(
        "--output", default="eval_results.json", help="Output results file"
    )
    args = parser.parse_args()

    _load_env()

    for var in ("OPENAI_API_KEY", "HOST", "USERNAME", "PASSWORD"):
        if var not in os.environ:
            print(f"Error: {var} environment variable not set", file=sys.stderr)
            sys.exit(1)

    print(f"Evaluating against alias: {args.alias}")
    print(f"Dataset: {args.dataset}")
    metrics = evaluate(args.alias, args.dataset, args.output)

    print("\n=== Evaluation Results ===")
    print(f"  Recall@1:     {metrics['recall_at_1']:.1%}")
    print(f"  Recall@3:     {metrics['recall_at_3']:.1%}")
    print(f"  Recall@5:     {metrics['recall_at_5']:.1%}")
    print(f"  MRR:          {metrics['mrr']:.3f}")
    print(f"  Total:        {metrics['total_questions']}")
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
