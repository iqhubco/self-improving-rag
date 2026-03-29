"""Default retriever for LangGraph server backward compatibility.

Ports the proven hybrid search strategy from evaluate.py into the async
LangGraph agent: BM25 + kNN with RRF fusion, HyDE passage generation,
multi-query variant generation, HyDE BM25, and source deduplication.
"""

from __future__ import annotations

import asyncio
import json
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
    n: int = 3,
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
                        "- 9-10: Passage DIRECTLY answers the specific question — contains "
                        "the exact legal test, procedure, threshold, or principle asked about\n"
                        "- 7-8: Passage discusses the same legal concept but covers a "
                        "different aspect (e.g., a different step in the same procedure)\n"
                        "- 4-6: Passage is from the same area of law but addresses a "
                        "different issue entirely\n"
                        "- 1-3: Passage mentions related legal terms but is about a "
                        "different legal topic\n"
                        "- 0: Passage is completely unrelated\n\n"
                        "CRITICAL: Many passages will be from the SAME section of the "
                        "bench book. You must distinguish between passages that contain "
                        "the specific answer vs passages that are merely nearby. Give "
                        "the highest scores ONLY to passages containing the specific "
                        "legal content the question asks about.\n\n"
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
    # RRF rank is primary signal; LLM score is secondary.
    # Normalize: rank_score = 1/(rank+1), llm_score = score/10.
    # Blend: 0.75 * rank_score + 0.25 * llm_score.
    scored_hits: list[tuple[float, int, dict[str, Any]]] = []
    for i, hit in enumerate(hits):
        rank_score = 1.0 / (i + 1)
        llm_score = scores.get(i, 5.0) / 10.0
        blended = 0.75 * rank_score + 0.25 * llm_score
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


def _extract_section_prefix(source: str) -> str:
    """Extract the section prefix from a source ID.

    Source IDs follow the pattern '{section}-c{N}-s{M}' (e.g., '5.7.1-c3-s1').
    Returns the section part before the first '-c'.

    Args:
        source: Source ID string.

    Returns:
        Section prefix string.
    """
    idx = source.find("-c")
    if idx == -1:
        return source
    return source[:idx]


async def _expand_passage_window(
    client: Any,
    alias: str,
    hyde_embedding: list[float],
    deduped: list[dict[str, Any]],
    src_excludes: list[str],
) -> list[dict[str, Any]]:
    """Expand deduped results by fetching sibling passages from the same section.

    For each section represented in the deduped results, runs a kNN query
    (using the HyDE embedding) filtered to that section prefix. This brings
    in relevant passages from the same section that weren't in the original
    search results, addressing near-miss failures where the right section
    is retrieved but the wrong passage is kept.

    Args:
        client: AsyncOpenSearch client.
        alias: OpenSearch index alias to query.
        hyde_embedding: HyDE passage embedding for scoring siblings.
        deduped: Deduplicated hits from the initial retrieval.
        src_excludes: Fields to exclude from _source.

    Returns:
        Expanded and re-deduplicated list of hits (max 20).
    """
    # Collect existing sources and their section prefixes.
    existing_sources: set[str] = set()
    section_best_rank: dict[str, int] = {}  # section -> best rank in deduped

    for rank, hit in enumerate(deduped):
        source: str = hit["_source"].get("metadata", {}).get("source", "")
        existing_sources.add(source)
        prefix = _extract_section_prefix(source)
        if prefix not in section_best_rank:
            section_best_rank[prefix] = rank

    # Query for sibling passages in each section using HyDE kNN.
    unique_sections = list(section_best_rank.keys())
    if not unique_sections:
        return deduped

    # Build msearch body — one kNN query per section with prefix filter.
    msearch_body: list[str] = []
    for section in unique_sections:
        msearch_body.append(f'{{"index": "{alias}"}}')
        query_body = {
            "size": 5,
            "_source": {"excludes": src_excludes},
            "query": {
                "bool": {
                    "must": [
                        {"knn": {"embedding": {"vector": hyde_embedding, "k": 5}}},
                    ],
                    "filter": [
                        {"prefix": {"metadata.source": f"{section}-"}},
                    ],
                },
            },
        }
        msearch_body.append(json.dumps(query_body))

    msearch_str = "\n".join(msearch_body) + "\n"
    msearch_resp: dict[str, Any] = await client.msearch(body=msearch_str)

    # Merge sibling passages that aren't already in the deduped set.
    new_hits: list[tuple[float, dict[str, Any]]] = []
    for i, resp in enumerate(msearch_resp.get("responses", [])):
        if resp.get("error"):
            continue
        for hit in resp.get("hits", {}).get("hits", []):
            source = hit["_source"].get("metadata", {}).get("source", "")
            if source not in existing_sources:
                existing_sources.add(source)
                knn_score = float(hit.get("_score", 0.0))
                new_hits.append((knn_score, hit))

    if not new_hits:
        return deduped

    # Sort new hits by kNN score (descending) and take top candidates.
    new_hits.sort(key=lambda x: -x[0])

    # Replace weakest deduped results with higher-scoring siblings.
    # Keep pool at exactly the same size to avoid diluting the reranker.
    if len(deduped) <= len(new_hits):
        # More siblings than slots — just replace tail with best siblings.
        keep = max(len(deduped) - len(new_hits), len(deduped) // 2)
        return deduped[:keep] + [hit for _, hit in new_hits[: len(deduped) - keep]]

    # Fewer siblings — replace the last N deduped with siblings.
    n_replace = min(len(new_hits), len(deduped) // 3)  # Replace at most 1/3.
    if n_replace == 0:
        return deduped
    return deduped[:-n_replace] + [hit for _, hit in new_hits[:n_replace]]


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

            query_embedding, hyde_passage, variants = await asyncio.gather(
                query_emb_task,
                hyde_passage_task,
                variants_task,
            )

            # Generate HyDE and variant embeddings (variants in parallel).
            hyde_emb_task = _generate_embedding(session, hyde_passage)
            variant_emb_tasks = [_generate_embedding(session, v) for v in variants]
            all_emb_results = await asyncio.gather(
                hyde_emb_task,
                *variant_emb_tasks,
            )
            hyde_embedding: list[float] = all_emb_results[0]
            variant_embeddings: list[list[float]] = list(all_emb_results[1:])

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
        search_tasks = [
            client.search(index=alias, body=knn_body),
            client.search(index=alias, body=bm25_body),
            client.search(index=alias, body=hyde_knn_body),
            client.search(index=alias, body=hyde_bm25_body),
        ]
        search_tasks.extend(
            client.search(index=alias, body=vb) for vb in variant_bodies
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
        for i in range(len(variant_embeddings)):
            v_hits: list[dict[str, Any]] = search_results[4 + i]["hits"]["hits"]
            result_lists.append((v_hits, 0.5))

        fused = _multi_rrf_fuse(result_lists)

        # Step 4: Deduplicate by source (smart selection via HyDE score).
        deduped = _dedup_by_source(
            fused, limit=20, knn_scores=hyde_knn_scores,
        )

        # Step 5: Passage window expansion — fetch sibling passages from
        # the same section that weren't in the original search results.
        deduped = await _expand_passage_window(
            client, alias, hyde_embedding, deduped, src_excludes,
        )

        # Step 6: LLM rerank with legal-specific prompt.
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
            "Hybrid retrieval: %d docs from %d search signals",
            len(docs),
            len(result_lists),
        )

    finally:
        await client.close()

    return {"docs": docs}
