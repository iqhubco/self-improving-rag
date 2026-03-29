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
from sentence_transformers import CrossEncoder

_openai_client: OpenAI | None = None
_cross_encoder: CrossEncoder | None = None


def _get_cross_encoder() -> CrossEncoder:
    """Get or create a shared CrossEncoder for reranking."""
    global _cross_encoder  # noqa: PLW0603
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder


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


def _generate_hyde_passage(question: str) -> str:
    """Generate a hypothetical passage that would answer the question."""
    client = _get_openai_client()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Victorian bench book passage generator. "
                    "Given a legal question, write a short passage (2-3 sentences) "
                    "that would appear in a judicial bench book and directly answer "
                    "the question. Use formal legal language. Do not include the "
                    "question itself."
                ),
            },
            {"role": "user", "content": question},
        ],
        temperature=0.0,
        max_tokens=150,
    )
    return resp.choices[0].message.content or ""


def _generate_query_variants(question: str, n: int = 3) -> list[str]:
    """Generate alternative phrasings of a question using GPT-4o-mini.

    Produces query variants that rephrase the question using different legal
    terminology, key concept extraction, and alternative phrasing to capture
    different retrieval signals.
    """
    client = _get_openai_client()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a legal search query reformulator. Given a question about "
                    "Victorian law, generate exactly {n} alternative search queries that "
                    "would help find the relevant passage in a judicial bench book. "
                    "Each variant should use different legal terminology or phrasing. "
                    "Return ONLY the queries, one per line, no numbering or bullets."
                ).format(n=n),
            },
            {"role": "user", "content": question},
        ],
        temperature=0.7,
        max_tokens=200,
    )
    text = resp.choices[0].message.content or ""
    variants = [line.strip() for line in text.strip().split("\n") if line.strip()]
    return variants[:n]


def _multi_rrf_fuse(
    result_lists: list[tuple[list[dict[str, Any]], float]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Fuse multiple result lists using weighted RRF."""
    scores: dict[str, float] = {}
    hit_map: dict[str, dict[str, Any]] = {}

    for hits, weight in result_lists:
        for rank, hit in enumerate(hits):
            doc_id: str = hit["_id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank + 1)
            if doc_id not in hit_map:
                hit_map[doc_id] = hit

    sorted_ids = sorted(scores, key=lambda d: scores[d], reverse=True)
    return [hit_map[doc_id] for doc_id in sorted_ids]


def _rerank_results(
    query: str,
    hits: list[dict[str, Any]],
    top_k: int = 10,
    cross_encoder_weight: float = 0.05,
) -> list[dict[str, Any]]:
    """Rerank hits by blending original rank score with cross-encoder score.

    Uses a weighted combination: (1-w)*rank_score + w*normalized_ce_score
    so the cross-encoder adjusts rather than replaces the existing ranking.
    """
    if not hits:
        return hits
    encoder = _get_cross_encoder()
    passages = [hit["_source"].get("chunk", "") for hit in hits]
    pairs = [[query, p] for p in passages]
    ce_scores = encoder.predict(pairs)

    # Normalize cross-encoder scores to [0, 1]
    ce_min = float(min(ce_scores))
    ce_max = float(max(ce_scores))
    ce_range = ce_max - ce_min if ce_max > ce_min else 1.0

    blended: list[tuple[float, dict[str, Any]]] = []
    for i, hit in enumerate(hits):
        rank_score = 1.0 / (i + 1)  # rank-based score
        ce_norm = (float(ce_scores[i]) - ce_min) / ce_range
        score = (1 - cross_encoder_weight) * rank_score + cross_encoder_weight * ce_norm
        blended.append((score, hit))

    blended.sort(key=lambda x: x[0], reverse=True)
    return [hit for _, hit in blended[:top_k]]


def _hybrid_search(
    client: Any,
    alias: str,
    query: str,
    embedding: list[float],
    top_k: int = 10,
    hyde_embedding: list[float] | None = None,
    rerank: bool = False,
    variant_embeddings: list[list[float]] | None = None,
) -> list[dict[str, Any]]:
    """Run hybrid BM25 + kNN search, fuse with RRF, deduplicate by source."""
    knn_body: dict[str, Any] = {
        "size": 100,
        "query": {"knn": {"embedding": {"vector": embedding, "k": 100}}},
    }
    bm25_body: dict[str, Any] = {
        "size": 50,
        "query": {
            "multi_match": {
                "query": query,
                "fields": [
                    "chunk^2.0",
                    "metadata.title^3.0",
                    "metadata.footnotes^0.5",
                ],
                "type": "best_fields",
            }
        },
    }

    knn_resp = client.search(index=alias, body=knn_body)
    bm25_resp = client.search(index=alias, body=bm25_body)

    result_lists: list[tuple[list[dict[str, Any]], float]] = [
        (knn_resp["hits"]["hits"], 2.0),
        (bm25_resp["hits"]["hits"], 1.0),
    ]

    if hyde_embedding is not None:
        hyde_knn_body: dict[str, Any] = {
            "size": 100,
            "query": {"knn": {"embedding": {"vector": hyde_embedding, "k": 100}}},
        }
        hyde_resp = client.search(index=alias, body=hyde_knn_body)
        result_lists.append((hyde_resp["hits"]["hits"], 2.0))

    # Add multi-query variant kNN searches
    if variant_embeddings:
        for v_emb in variant_embeddings:
            v_body: dict[str, Any] = {
                "size": 100,
                "query": {"knn": {"embedding": {"vector": v_emb, "k": 100}}},
            }
            v_resp = client.search(index=alias, body=v_body)
            result_lists.append((v_resp["hits"]["hits"], 0.5))

    fused = _multi_rrf_fuse(result_lists)

    # Deduplicate by source first
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    dedup_limit = 30 if rerank else top_k
    for hit in fused:
        source = hit["_source"].get("metadata", {}).get("source", "")
        if source and source in seen:
            continue
        if source:
            seen.add(source)
        deduped.append(hit)
        if len(deduped) >= dedup_limit:
            break

    if rerank:
        # Rerank top-20 deduped candidates with cross-encoder, keep top_k
        deduped = _rerank_results(query, deduped, top_k=top_k)

    return deduped[:top_k]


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
    alias: str,
    dataset_path: str,
    output_path: str,
    use_hyde: bool = False,
    use_rerank: bool = False,
    use_multi_query: bool = False,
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
            hyde_emb = None
            if use_hyde:
                hyde_passage = _generate_hyde_passage(question)
                hyde_emb = _generate_embedding(hyde_passage)
            variant_embs = None
            if use_multi_query:
                variants = _generate_query_variants(question)
                variant_embs = [_generate_embedding(v) for v in variants]
            results = _hybrid_search(
                client, alias, question, embedding,
                hyde_embedding=hyde_emb, rerank=use_rerank,
                variant_embeddings=variant_embs,
            )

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


def _invoke_langgraph(question: str, base_url: str = "http://127.0.0.1:2024") -> dict[str, Any]:
    """Invoke the LangGraph agent via HTTP and return the graph output."""
    import urllib.error
    import urllib.request

    url = f"{base_url.rstrip('/')}/runs/wait"
    payload = {
        "assistant_id": "agent",
        "input": {"messages": [{"role": "user", "content": question}]},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LangGraph HTTP {e.code}: {detail}") from e


def _create_arize_experiment(
    experiment_name: str,
    arize_dataset_id: str,
    langgraph_url: str = "http://127.0.0.1:2024",
) -> None:
    """Run an Arize experiment by calling the LangGraph agent.

    Each task invocation hits the LangGraph server so traces flow through
    the instrumented agent into Arize.
    """
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

    from arize import ArizeClient
    from arize.experiments import EvaluationResult

    api_key = os.environ.get("ARIZE_API_KEY", "")
    if not api_key:
        print("  Warning: ARIZE_API_KEY not set, skipping experiment", file=sys.stderr)
        return

    arize_client = ArizeClient(api_key=api_key, request_verify=False)

    def task(dataset_row: dict[str, Any]) -> dict[str, Any]:
        question = dataset_row.get("question", "")
        return _invoke_langgraph(question, base_url=langgraph_url)

    def _get_sources(output: dict[str, Any]) -> list[str]:
        docs = output.get("docs", [])
        return [
            doc.get("metadata", {}).get("source", "")
            for doc in docs
        ]

    def recall_at_1_evaluator(
        output: dict[str, Any], dataset_row: dict[str, Any]
    ) -> EvaluationResult:
        relevant_id = dataset_row.get("relevant_passage_id", "")
        sources = _get_sources(output)
        is_hit = relevant_id in sources[:1]
        return EvaluationResult(
            score=float(is_hit),
            label="hit" if is_hit else "miss",
            explanation=f"relevant: {relevant_id}, top-1: {sources[:1]}",
        )

    def recall_at_5_evaluator(
        output: dict[str, Any], dataset_row: dict[str, Any]
    ) -> EvaluationResult:
        relevant_id = dataset_row.get("relevant_passage_id", "")
        sources = _get_sources(output)
        is_hit = relevant_id in sources[:5]
        rank = sources.index(relevant_id) + 1 if is_hit else None
        return EvaluationResult(
            score=float(is_hit),
            label="hit" if is_hit else "miss",
            explanation=f"relevant: {relevant_id}, rank: {rank}, top-5: {sources[:5]}",
        )

    def recall_at_10_evaluator(
        output: dict[str, Any], dataset_row: dict[str, Any]
    ) -> EvaluationResult:
        relevant_id = dataset_row.get("relevant_passage_id", "")
        sources = _get_sources(output)
        is_hit = relevant_id in sources[:10]
        rank = sources.index(relevant_id) + 1 if is_hit else None
        return EvaluationResult(
            score=float(is_hit),
            label="hit" if is_hit else "miss",
            explanation=f"relevant: {relevant_id}, rank: {rank}, sources: {sources}",
        )

    print(f"\nRunning Arize experiment via LangGraph at {langgraph_url}...")
    try:
        _experiment, _df = arize_client.experiments.run(
            name=experiment_name,
            dataset=arize_dataset_id,
            task=task,
            evaluators=[
                recall_at_1_evaluator,
                recall_at_5_evaluator,
                recall_at_10_evaluator,
            ],
            dry_run=False,
        )
        print(f"  Arize experiment '{experiment_name}' complete")
    except Exception as e:
        print(f"  Warning: Arize experiment failed: {e}", file=sys.stderr)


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
    parser.add_argument(
        "--experiment-name", help="Create an Arize experiment with this name"
    )
    parser.add_argument(
        "--arize-dataset-id", help="Arize dataset ID to create experiment against"
    )
    parser.add_argument(
        "--hyde", action="store_true",
        help="Use HyDE (hypothetical document embedding) for queries",
    )
    parser.add_argument(
        "--rerank", action="store_true",
        help="Rerank candidates with cross-encoder model",
    )
    parser.add_argument(
        "--multi-query", action="store_true",
        help="Generate query variants via LLM for multi-signal retrieval",
    )
    args = parser.parse_args()

    _load_env()

    for var in ("OPENAI_API_KEY", "HOST", "USERNAME", "PASSWORD"):
        if var not in os.environ:
            print(f"Error: {var} environment variable not set", file=sys.stderr)
            sys.exit(1)

    print(f"Evaluating against alias: {args.alias}")
    print(f"Dataset: {args.dataset}")
    if args.hyde:
        print("Using HyDE (hypothetical document embedding)")
    if args.rerank:
        print("Using cross-encoder reranking")
    if args.multi_query:
        print("Using multi-query retrieval (LLM-generated variants)")
    metrics = evaluate(
        args.alias, args.dataset, args.output,
        use_hyde=args.hyde, use_rerank=args.rerank,
        use_multi_query=args.multi_query,
    )

    print("\n=== Evaluation Results ===")
    print(f"  Recall@1:     {metrics['recall_at_1']:.1%}")
    print(f"  Recall@3:     {metrics['recall_at_3']:.1%}")
    print(f"  Recall@5:     {metrics['recall_at_5']:.1%}")
    print(f"  MRR:          {metrics['mrr']:.3f}")
    print(f"  Total:        {metrics['total_questions']}")
    print(f"\nResults saved to {args.output}")

    # Create Arize experiment if requested
    if args.experiment_name and args.arize_dataset_id:
        _create_arize_experiment(
            args.experiment_name,
            args.arize_dataset_id,
        )
    elif args.experiment_name and not args.arize_dataset_id:
        print("\n  Warning: --experiment-name requires --arize-dataset-id", file=sys.stderr)


if __name__ == "__main__":
    main()
