"""OpenSearch loader for bulk indexing embedded chunks."""

from __future__ import annotations

import logging
import os
from typing import Any

from opensearchpy import OpenSearch

from index_pipeline.config import IndexPipelineConfig
from index_pipeline.embedder import MODEL_DIMENSIONS, EmbeddedChunk

logger = logging.getLogger(__name__)

# Similarity metric mapping for OpenSearch knn_vector space_type.
SIMILARITY_METRICS: dict[str, str] = {
    "cosine": "cosinesimil",
    "l2": "l2",
    "dot_product": "innerproduct",
}


def load(
    chunks: list[EmbeddedChunk],
    index_name: str,
    alias_name: str,
    config: IndexPipelineConfig,
) -> str:
    """Create an OpenSearch index and bulk load embedded chunks.

    Args:
        chunks: Embedded chunks to index.
        index_name: Name for the new index (e.g. {experiment_id}_iter_{n}).
        alias_name: Alias name (e.g. {experiment_id}_active).
        config: Pipeline config with similarity_metric and embedding_model.

    Returns:
        The created index name.
    """
    client = _get_client()
    dimensions = MODEL_DIMENSIONS[config.embedding_model]
    space_type = SIMILARITY_METRICS.get(config.similarity_metric, "cosinesimil")

    _create_index(client, index_name, dimensions, space_type)
    _bulk_load(client, index_name, chunks)
    _swap_alias(client, index_name, alias_name)

    logger.info("Load complete: %d chunks into index %s", len(chunks), index_name)
    return index_name


def _get_client() -> OpenSearch:
    """Create an OpenSearch client from environment variables."""
    host = os.environ["HOST"]
    username = os.environ["USERNAME"]
    password = os.environ["PASSWORD"]

    return OpenSearch(
        hosts=[{"host": host, "port": 443}],
        http_auth=(username, password),
        use_ssl=True,
        verify_certs=True,
    )


def _create_index(
    client: OpenSearch,
    index_name: str,
    dimensions: int,
    space_type: str,
) -> None:
    """Create an OpenSearch index with the appropriate mapping.

    Args:
        client: OpenSearch client.
        index_name: Name for the new index.
        dimensions: Embedding vector dimensions.
        space_type: kNN space type for similarity.
    """
    mapping: dict[str, Any] = {
        "settings": {
            "index": {
                "knn": True,
            },
        },
        "mappings": {
            "properties": {
                "text": {
                    "type": "text",
                    "fields": {
                        "keyword": {"type": "keyword"},
                    },
                },
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dimensions,
                    "method": {
                        "name": "hnsw",
                        "space_type": space_type,
                        "engine": "nmslib",
                    },
                },
                "metadata": {
                    "type": "nested",
                    "properties": {
                        "source": {"type": "keyword"},
                        "page": {"type": "keyword"},
                        "section": {"type": "keyword"},
                        "position": {"type": "integer"},
                    },
                },
                "enrichments": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "text"},
                        "keywords": {"type": "keyword"},
                        "hypothetical_questions": {"type": "text"},
                    },
                },
            },
        },
    }

    logger.info(
        "Creating index %s (dims=%d, space=%s)", index_name, dimensions, space_type
    )
    client.indices.create(index=index_name, body=mapping)


def _bulk_load(
    client: OpenSearch,
    index_name: str,
    chunks: list[EmbeddedChunk],
) -> None:
    """Bulk load chunks into the index.

    Args:
        client: OpenSearch client.
        index_name: Target index name.
        chunks: Chunks to load.
    """
    if not chunks:
        logger.warning("No chunks to load")
        return

    bulk_body: list[dict[str, Any]] = []
    for i, chunk in enumerate(chunks):
        bulk_body.append({"index": {"_index": index_name, "_id": str(i)}})
        doc: dict[str, Any] = {
            "text": chunk.text,
            "embedding": chunk.embedding,
            "metadata": chunk.metadata,
            "enrichments": {
                "summary": chunk.summary,
                "keywords": chunk.keywords,
                "hypothetical_questions": chunk.hypothetical_questions,
            },
        }
        bulk_body.append(doc)

    logger.info("Bulk loading %d chunks into %s", len(chunks), index_name)
    response: Any = client.bulk(body=bulk_body, refresh="wait_for")

    if response.get("errors"):
        error_items = [
            item
            for item in response.get("items", [])
            if "error" in item.get("index", {})
        ]
        logger.error("Bulk load errors: %d items failed", len(error_items))
        for item in error_items[:5]:
            logger.error("  %s", item["index"]["error"])
    else:
        logger.info("Bulk load successful: %d chunks", len(chunks))


def cleanup_old_indexes(
    experiment_id: str,
    metrics_by_iteration: dict[int, float],
    keep_last: int = 3,
) -> None:
    """Delete old OpenSearch indexes, keeping recent and best-performing ones.

    Retains the last ``keep_last`` indexes plus the best-performing index
    (by Recall@5). All other experiment indexes are deleted.

    Args:
        experiment_id: Experiment UUID used to identify indexes.
        metrics_by_iteration: Mapping of iteration number to Recall@5 score.
        keep_last: Number of most-recent indexes to keep.
    """
    client = _get_client()
    pattern = f"{experiment_id}_iter_*"

    # List all indexes matching this experiment.
    existing: dict[str, Any] = client.indices.get(
        index=pattern, ignore_unavailable=True
    )
    if not existing:
        logger.info("No indexes found matching %s", pattern)
        return

    # Parse iteration numbers from index names.
    iter_indexes: dict[int, str] = {}
    for idx_name in existing:
        # Index name format: {experiment_id}_iter_{n}
        suffix = idx_name.rsplit("_iter_", 1)
        if len(suffix) == 2:
            try:
                iter_num = int(suffix[1])
                iter_indexes[iter_num] = idx_name
            except ValueError:
                continue

    if not iter_indexes:
        return

    # Determine which indexes to keep.
    sorted_iters = sorted(iter_indexes.keys())
    keep_iters: set[int] = set(sorted_iters[-keep_last:])

    # Find the best-performing iteration by Recall@5.
    if metrics_by_iteration:
        best_iter = max(metrics_by_iteration, key=lambda k: metrics_by_iteration[k])
        keep_iters.add(best_iter)

    # Delete indexes not in the keep set.
    to_delete = [iter_indexes[n] for n in sorted_iters if n not in keep_iters]
    kept = [iter_indexes[n] for n in sorted_iters if n in keep_iters]

    if to_delete:
        logger.info(
            "Cleaning up %d old indexes for experiment %s",
            len(to_delete),
            experiment_id,
        )
        for idx_name in to_delete:
            try:
                client.indices.delete(index=idx_name)
                logger.info("  Deleted index: %s", idx_name)
            except Exception:
                logger.exception("  Failed to delete index: %s", idx_name)
    else:
        logger.info("No indexes to clean up for experiment %s", experiment_id)

    logger.info("Kept indexes: %s", [name for name in kept])


def _swap_alias(
    client: OpenSearch,
    new_index: str,
    alias_name: str,
) -> None:
    """Atomically swap an alias to point to a new index.

    Removes the alias from any existing index and adds it to the new index
    in a single API call.

    Args:
        client: OpenSearch client.
        new_index: The new index to point the alias to.
        alias_name: The alias name to swap.
    """
    actions: list[dict[str, Any]] = []

    # Find existing indexes using this alias.
    if client.indices.exists_alias(name=alias_name):
        existing: Any = client.indices.get_alias(name=alias_name)
        for old_index in existing:
            actions.append({"remove": {"index": old_index, "alias": alias_name}})

    actions.append({"add": {"index": new_index, "alias": alias_name}})

    logger.info("Swapping alias %s to index %s", alias_name, new_index)
    client.indices.update_aliases(body={"actions": actions})
