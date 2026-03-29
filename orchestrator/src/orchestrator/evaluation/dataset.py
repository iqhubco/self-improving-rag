"""Upload Q&A pairs as an Arize dataset."""

from __future__ import annotations

import logging
import os
from typing import Any

from arize import ArizeClient

logger = logging.getLogger(__name__)


def upload_qa_dataset(
    qa_pairs: list[dict[str, str]],
    experiment_name: str,
) -> str:
    """Upload Q&A pairs as an Arize dataset and return the dataset ID.

    Creates a dataset from a list of Q&A pair dicts with columns:
    question, answer, relevant_passage_id.

    Args:
        qa_pairs: List of dicts with question, answer, relevant_passage_id keys.
        experiment_name: Experiment name (kebab-case) used to name the dataset.

    Returns:
        The Arize dataset ID string.
    """
    api_key = os.environ.get("ARIZE_API_KEY", "")
    space_id = os.environ.get("ARIZE_SPACE_ID", "")
    client = ArizeClient(api_key=api_key, request_verify=False)

    dataset_name = f"{experiment_name}-qa-dataset"

    # Select only the columns needed for evaluation
    examples: list[dict[str, Any]] = [
        {
            "question": row.get("question", ""),
            "answer": row.get("answer", ""),
            "relevant_passage_id": row.get("relevant_passage_id", ""),
        }
        for row in qa_pairs
    ]

    logger.info(
        "Uploading Arize dataset '%s' with %d rows", dataset_name, len(examples)
    )

    dataset = client.datasets.create(
        name=dataset_name,
        space=space_id,
        examples=examples,
    )

    dataset_id: str = str(dataset.id)
    logger.info("Created Arize dataset '%s' with ID '%s'", dataset_name, dataset_id)

    return dataset_id
