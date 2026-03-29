"""Entry point for running the full index pipeline."""

from __future__ import annotations

import logging

from index_pipeline.config import IndexPipelineConfig
from index_pipeline.embedder import embed
from index_pipeline.enricher import enrich
from index_pipeline.loader import load
from index_pipeline.parser import ParsedDocument
from index_pipeline.splitter import split

logger = logging.getLogger(__name__)


def run_pipeline(
    parsed_docs: list[ParsedDocument],
    config: IndexPipelineConfig,
    index_name: str,
    alias_name: str,
) -> str:
    """Run the full index pipeline: split -> enrich -> embed -> load.

    Args:
        parsed_docs: Pre-parsed corpus documents.
        config: Pipeline configuration controlling chunking, enrichment,
            embedding, and indexing behavior.
        index_name: Name for the new OpenSearch index.
        alias_name: Alias to point at the new index after loading.

    Returns:
        The created index name.
    """
    logger.info("Starting index pipeline for index '%s'", index_name)
    logger.info("Config: %s", config.to_dict())

    logger.info("Stage 1/4: Splitting %d documents", len(parsed_docs))
    chunks = split(parsed_docs, config)
    logger.info("Split into %d chunks", len(chunks))

    logger.info("Stage 2/4: Enriching %d chunks", len(chunks))
    enriched = enrich(chunks, config)
    logger.info("Enriched %d chunks", len(enriched))

    logger.info("Stage 3/4: Embedding %d chunks", len(enriched))
    embedded = embed(enriched, config)
    logger.info("Embedded %d chunks", len(embedded))

    logger.info("Stage 4/4: Loading %d chunks into OpenSearch", len(embedded))
    created_index = load(embedded, index_name, alias_name, config)
    logger.info("Pipeline complete. Created index: %s", created_index)

    return created_index
