"""Default retriever for LangGraph server backward compatibility.

Ports the proven hybrid search strategy from evaluate.py into the async
LangGraph agent: BM25 + kNN with RRF fusion, HyDE passage generation,
multi-query variant generation, HyDE BM25, and source deduplication.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import aiohttp
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


async def _openai_post(
    session: aiohttp.ClientSession,
    endpoint: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Make an async POST request to the OpenAI API.

    Args:
        session: Active aiohttp session.
        endpoint: API path (e.g. '/v1/embeddings').
        payload: JSON request body.

    Returns:
        Parsed JSON response.
    """
    async with session.post(
        f"https://api.openai.com{endpoint}",
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=aiohttp.ClientTimeout(total=30),
    ) as resp:
        data: dict[str, Any] = await resp.json()
        return data


async def _generate_embedding(
    session: aiohttp.ClientSession,
    text: str,
) -> list[float]:
    """Generate embedding via OpenAI text-embedding-3-large (3072 dims).

    Args:
        session: Active aiohttp session.
        text: Text to embed.

    Returns:
        Embedding vector as list of floats.
    """
    data = await _openai_post(
        session,
        "/v1/embeddings",
        {
            "model": "text-embedding-3-large",
            "input": text,
            "dimensions": 3072,
        },
    )
    embedding: list[float] = data["data"][0]["embedding"]
    return embedding


async def _generate_hyde_passage(
    session: aiohttp.ClientSession,
    question: str,
) -> str:
    """Generate a hypothetical passage that would answer the question.

    Uses GPT-4o-mini to create a passage in the style of a Victorian bench
    book, which is then embedded to provide an alternative search signal.

    Args:
        session: Active aiohttp session.
        question: User's legal question.

    Returns:
        Generated passage text.
    """
    data = await _openai_post(
        session,
        "/v1/chat/completions",
        {
            "model": "gpt-4o-mini",
            "messages": [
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
            "temperature": 0.0,
            "max_tokens": 150,
        },
    )
    content: str = data["choices"][0]["message"]["content"] or ""
    return content


async def _generate_query_variants(
    session: aiohttp.ClientSession,
    question: str,
    n: int = 2,
) -> list[str]:
    """Generate alternative phrasings of a question using GPT-4o-mini.

    Args:
        session: Active aiohttp session.
        question: Original user question.
        n: Number of variants to generate.

    Returns:
        List of alternative query strings.
    """
    data = await _openai_post(
        session,
        "/v1/chat/completions",
        {
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are a legal search query reformulator. Given a question about "
                        f"Victorian law, generate exactly {n} alternative search queries that "
                        f"would help find the relevant passage in a judicial bench book. "
                        f"Each variant should use different legal terminology or phrasing. "
                        f"Return ONLY the queries, one per line, no numbering or bullets."
                    ),
                },
                {"role": "user", "content": question},
            ],
            "temperature": 0.7,
            "max_tokens": 200,
        },
    )
    text: str = data["choices"][0]["message"]["content"] or ""
    variants = [line.strip() for line in text.strip().split("\n") if line.strip()]
    return variants[:n]


async def _decompose_query(
    session: aiohttp.ClientSession,
    question: str,
) -> list[str]:
    """Decompose a complex question into focused sub-queries.

    Breaks multi-faceted legal questions into simpler, independent aspects
    that can each be searched separately. For simple questions, returns a
    single-element list with just the original question.

    Args:
        session: Active aiohttp session.
        question: Original user question.

    Returns:
        List of 1-3 focused sub-queries.
    """
    data = await _openai_post(
        session,
        "/v1/chat/completions",
        {
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a legal query decomposition expert for Victorian (Australian) "
                        "judicial bench books. Given a legal question, determine if it asks "
                        "about multiple distinct legal aspects. If so, decompose it into 2-3 "
                        "focused sub-queries, each targeting a single legal concept or "
                        "procedure. If the question is already focused on a single aspect, "
                        "return just that question.\n\n"
                        "Rules:\n"
                        "- Each sub-query should be independently searchable\n"
                        "- Preserve specific legal terminology from the original\n"
                        "- Sub-queries should target different passages/sections\n"
                        "- Return ONLY the queries, one per line, no numbering or bullets"
                    ),
                },
                {"role": "user", "content": question},
            ],
            "temperature": 0.0,
            "max_tokens": 200,
        },
    )
    text: str = data["choices"][0]["message"]["content"] or ""
    sub_queries = [line.strip() for line in text.strip().split("\n") if line.strip()]
    return sub_queries[:3]


def _multi_rrf_fuse(
    result_lists: list[tuple[list[dict[str, Any]], float]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Fuse multiple result lists using weighted Reciprocal Rank Fusion.

    Args:
        result_lists: Each tuple is (hits, weight) where hits are OpenSearch
            response hits and weight controls the contribution.
        k: RRF constant controlling rank sensitivity.

    Returns:
        Fused and sorted list of hits.
    """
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


async def _llm_rerank(
    session: aiohttp.ClientSession,
    query: str,
    hits: list[dict[str, Any]],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Rerank passages using GPT-4o-mini with a legal-domain-specific prompt.

    Scores each passage independently on a 0-10 scale for relevance to the
    legal question, then returns the top_k passages sorted by score.

    Args:
        session: Active aiohttp session.
        query: User's legal question.
        hits: Deduplicated OpenSearch hits to rerank.
        top_k: Number of top results to return.

    Returns:
        Reranked list of hits, limited to top_k.
    """
    if len(hits) <= 1:
        return hits[:top_k]

    # Build batch prompt — score all passages in one call for efficiency.
    passage_texts: list[str] = []
    for i, hit in enumerate(hits):
        chunk = hit["_source"].get("chunk", "")
        title = hit["_source"].get("metadata", {}).get("title", "")
        label = f"[{i}] Title: {title}\nPassage: {chunk}" if title else f"[{i}] {chunk}"
        passage_texts.append(label)

    passages_block = "\n---\n".join(passage_texts)

    data = await _openai_post(
        session,
        "/v1/chat/completions",
        {
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a legal information retrieval expert specializing in "
                        "Victorian (Australian) law and judicial bench books. "
                        "Given a legal question and numbered passages from a bench book, "
                        "score each passage's relevance from 0 to 10.\n\n"
                        "Scoring criteria:\n"
                        "- 10: Passage directly addresses the specific legal question\n"
                        "- 7-9: Passage covers the legal topic and contains useful guidance\n"
                        "- 4-6: Passage is related but doesn't directly answer the question\n"
                        "- 1-3: Passage is from a related area of law but not relevant\n"
                        "- 0: Passage is completely unrelated\n\n"
                        "Focus on whether the passage provides the specific legal guidance, "
                        "procedure, or principle the question asks about. A passage from "
                        "the correct section of the bench book that addresses a different "
                        "sub-topic should score lower than one that directly answers.\n\n"
                        "Respond ONLY with scores in the format: 0:7,1:3,2:9,... "
                        "(passage_index:score pairs, comma-separated, no spaces)"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nPassages:\n{passages_block}",
                },
            ],
            "temperature": 0.0,
            "max_tokens": 200,
        },
    )

    scores_text: str = data["choices"][0]["message"]["content"] or ""

    # Parse scores — gracefully handle malformed output.
    scores: dict[int, float] = {}
    for pair in scores_text.strip().split(","):
        pair = pair.strip()
        if ":" not in pair:
            continue
        try:
            idx_str, score_str = pair.split(":", 1)
            scores[int(idx_str.strip())] = float(score_str.strip())
        except (ValueError, IndexError):
            continue

    # Blend LLM score with original RRF rank position.
    # RRF rank is primary signal; LLM score is secondary tiebreaker.
    # Normalize: rank_score = 1/(rank+1), llm_score = score/10.
    # Blend: 0.8 * rank_score + 0.2 * llm_score.
    scored_hits: list[tuple[float, int, dict[str, Any]]] = []
    for i, hit in enumerate(hits):
        rank_score = 1.0 / (i + 1)
        llm_score = scores.get(i, 5.0) / 10.0
        blended = 0.8 * rank_score + 0.2 * llm_score
        scored_hits.append((blended, i, hit))
    scored_hits.sort(key=lambda x: (-x[0], x[1]))

    return [hit for _, _, hit in scored_hits[:top_k]]


def _dedup_by_source(
    fused: list[dict[str, Any]],
    limit: int = 10,
    knn_scores: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Deduplicate hits by source, picking the best passage per source.

    When knn_scores is provided, selects the passage with the highest
    kNN similarity score from each source group. This addresses near-miss
    failures where the right section is retrieved but the wrong passage
    is kept by RRF rank alone.

    Inter-source ordering is preserved based on best RRF rank per source.

    Args:
        fused: RRF-fused hits in rank order.
        limit: Maximum number of deduplicated results.
        knn_scores: Optional mapping of doc_id to kNN cosine similarity.

    Returns:
        Deduplicated hits list.
    """
    # Group hits by source, tracking their RRF rank position.
    source_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    no_source: list[tuple[int, dict[str, Any]]] = []

    for rank, hit in enumerate(fused):
        source: str = hit["_source"].get("metadata", {}).get("source", "")
        if not source:
            no_source.append((rank, hit))
            continue
        if source not in source_groups:
            source_groups[source] = []
        source_groups[source].append((rank, hit))

    # For each source, pick the best passage.
    best_per_source: list[tuple[int, dict[str, Any]]] = []
    for group in source_groups.values():
        # Use the best RRF rank for inter-source ordering.
        best_rrf_rank = min(rank for rank, _ in group)

        if len(group) == 1 or knn_scores is None:
            # Keep the highest-ranked passage.
            best_per_source.append((best_rrf_rank, group[0][1]))
        else:
            # Pick passage with highest kNN similarity to query.
            best_hit = group[0][1]
            best_score = -1.0
            for _, hit in group:
                score = knn_scores.get(hit["_id"], -1.0)
                if score > best_score:
                    best_score = score
                    best_hit = hit
            best_per_source.append((best_rrf_rank, best_hit))

    best_per_source.extend(no_source)
    # Sort by original RRF rank to preserve inter-source ordering.
    best_per_source.sort(key=lambda x: x[0])

    return [hit for _, hit in best_per_source[:limit]]


async def default_retrieve(state: Any) -> dict[str, Any]:
    """Retrieve documents using hybrid BM25+kNN with HyDE and multi-query.

    Pipeline:
    1. Generate query embedding + HyDE passage + multi-query variants
       (all in parallel).
    2. Run BM25 + kNN + HyDE kNN + HyDE BM25 + variant kNN searches.
    3. Fuse results with weighted RRF.
    4. Deduplicate by source.

    Args:
        state: Graph state with messages.

    Returns:
        Dict with 'docs' key containing retrieved documents.
    """
    from opensearchpy import AsyncOpenSearch

    message = state.messages[-1]
    if hasattr(message, "content"):
        query: str = message.content
    elif isinstance(message, dict):
        query = str(message.get("content", str(message)))
    else:
        query = str(message)

    alias = os.environ["INDEX"]

    client = AsyncOpenSearch(
        hosts=[{"host": os.environ["HOST"], "port": 443}],
        http_auth=(os.environ["USERNAME"], os.environ["PASSWORD"]),
        use_ssl=True,
        verify_certs=True,
    )

    try:
        async with aiohttp.ClientSession() as session:
            # Step 1: Generate all embeddings and LLM outputs in parallel.
            query_emb_task = _generate_embedding(session, query)
            hyde_passage_task = _generate_hyde_passage(session, query)
            variants_task = _generate_query_variants(session, query)
            decompose_task = _decompose_query(session, query)

            query_embedding, hyde_passage, variants, sub_queries = (
                await asyncio.gather(
                    query_emb_task,
                    hyde_passage_task,
                    variants_task,
                    decompose_task,
                )
            )

            # Filter out sub-queries that are too similar to the original.
            # If decomposition returned only the original query, skip it.
            unique_subs = [
                sq for sq in sub_queries
                if sq.lower().strip("?. ") != query.lower().strip("?. ")
            ]

            # Generate HyDE, variant, and sub-query embeddings in parallel.
            hyde_emb_task = _generate_embedding(session, hyde_passage)
            variant_emb_tasks = [_generate_embedding(session, v) for v in variants]
            sub_emb_tasks = [_generate_embedding(session, sq) for sq in unique_subs]
            all_emb_results = await asyncio.gather(
                hyde_emb_task,
                *variant_emb_tasks,
                *sub_emb_tasks,
            )
            hyde_embedding: list[float] = all_emb_results[0]
            n_variants = len(variants)
            variant_embeddings: list[list[float]] = list(
                all_emb_results[1:1 + n_variants]
            )
            sub_embeddings: list[list[float]] = list(
                all_emb_results[1 + n_variants:]
            )

        # Step 2: Run all searches in parallel.
        # Exclude embedding vectors from _source to reduce response size.
        src_excludes: list[str] = ["embedding"]
        knn_body: dict[str, Any] = {
            "size": 100,
            "_source": {"excludes": src_excludes},
            "query": {"knn": {"embedding": {"vector": query_embedding, "k": 100}}},
        }
        bm25_body: dict[str, Any] = {
            "size": 50,
            "_source": {"excludes": src_excludes},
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
        hyde_knn_body: dict[str, Any] = {
            "size": 100,
            "_source": {"excludes": src_excludes},
            "query": {"knn": {"embedding": {"vector": hyde_embedding, "k": 100}}},
        }
        hyde_bm25_body: dict[str, Any] = {
            "size": 50,
            "_source": {"excludes": src_excludes},
            "query": {
                "multi_match": {
                    "query": hyde_passage,
                    "fields": [
                        "chunk^2.0",
                        "metadata.title^3.0",
                    ],
                    "type": "best_fields",
                }
            },
        }
        variant_bodies: list[dict[str, Any]] = [
            {
                "size": 100,
                "_source": {"excludes": src_excludes},
                "query": {"knn": {"embedding": {"vector": v_emb, "k": 100}}},
            }
            for v_emb in variant_embeddings
        ]
        sub_bodies: list[dict[str, Any]] = [
            {
                "size": 100,
                "_source": {"excludes": src_excludes},
                "query": {"knn": {"embedding": {"vector": s_emb, "k": 100}}},
            }
            for s_emb in sub_embeddings
        ]

        search_tasks = [
            client.search(index=alias, body=knn_body),
            client.search(index=alias, body=bm25_body),
            client.search(index=alias, body=hyde_knn_body),
            client.search(index=alias, body=hyde_bm25_body),
        ]
        search_tasks.extend(
            client.search(index=alias, body=vb) for vb in variant_bodies
        )
        search_tasks.extend(
            client.search(index=alias, body=sb) for sb in sub_bodies
        )

        search_results = await asyncio.gather(*search_tasks)

        # Step 3: Fuse with weighted RRF.
        knn_hits: list[dict[str, Any]] = search_results[0]["hits"]["hits"]
        bm25_hits: list[dict[str, Any]] = search_results[1]["hits"]["hits"]
        hyde_hits: list[dict[str, Any]] = search_results[2]["hits"]["hits"]
        hyde_bm25_hits: list[dict[str, Any]] = search_results[3]["hits"]["hits"]

        # Extract HyDE kNN scores for smart dedup. HyDE embeddings represent
        # what the ideal passage looks like, providing a complementary signal
        # to the original query kNN scores already in RRF.
        hyde_knn_scores: dict[str, float] = {
            hit["_id"]: float(hit["_score"]) for hit in hyde_hits
        }

        result_lists: list[tuple[list[dict[str, Any]], float]] = [
            (knn_hits, 2.0),
            (bm25_hits, 1.0),
            (hyde_hits, 2.0),
            (hyde_bm25_hits, 1.0),
        ]
        n_base = 4
        for i in range(len(variant_embeddings)):
            v_hits: list[dict[str, Any]] = search_results[n_base + i]["hits"]["hits"]
            result_lists.append((v_hits, 0.5))
        n_after_variants = n_base + len(variant_embeddings)
        for i in range(len(sub_embeddings)):
            s_hits: list[dict[str, Any]] = search_results[
                n_after_variants + i
            ]["hits"]["hits"]
            result_lists.append((s_hits, 0.5))

        fused = _multi_rrf_fuse(result_lists)

        # Step 4: Deduplicate by source (smart selection via HyDE score).
        deduped = _dedup_by_source(
            fused, limit=20, knn_scores=hyde_knn_scores,
        )

        # Step 5: LLM rerank with legal-specific prompt.
        async with aiohttp.ClientSession() as rerank_session:
            reranked = await _llm_rerank(rerank_session, query, deduped, top_k=10)

        # Convert to LangChain Documents.
        docs: list[Document] = []
        for hit in reranked:
            docs.append(
                Document(
                    page_content=hit["_source"].get("chunk", ""),
                    metadata=hit["_source"].get("metadata", {}),
                )
            )

        logger.info(
            "Hybrid retrieval: %d docs from %d signals "
            "(%d variants, %d sub-queries)",
            len(docs),
            len(result_lists),
            len(variant_embeddings),
            len(sub_embeddings),
        )

    finally:
        await client.close()

    return {"docs": docs}
