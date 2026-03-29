"""Corpus parser for CSV and PDF files."""

from __future__ import annotations

import csv
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ParsedDocument:
    """A single parsed document from the corpus.

    Attributes:
        id: Unique identifier for the document.
        title: Title of the document or section.
        text: Full text content.
        metadata: Additional metadata (e.g., footnotes, page number).
    """

    id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedDocument:
        """Deserialize from a dictionary."""
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            text=str(data["text"]),
            metadata=dict(data.get("metadata", {})),
        )


def _parse_csv(file_path: Path) -> list[ParsedDocument]:
    """Parse a CSV corpus file into documents.

    Expects columns: id, title, text, footnotes.

    Args:
        file_path: Path to the CSV file.

    Returns:
        List of parsed documents, one per row.
    """
    docs: list[ParsedDocument] = []
    with open(file_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metadata: dict[str, Any] = {}
            if row.get("footnotes"):
                metadata["footnotes"] = row["footnotes"]
            docs.append(
                ParsedDocument(
                    id=row.get("id", ""),
                    title=row.get("title", ""),
                    text=row.get("text", ""),
                    metadata=metadata,
                )
            )
    logger.info("Parsed %d documents from CSV: %s", len(docs), file_path.name)
    return docs


def _parse_pdf(file_path: Path) -> list[ParsedDocument]:
    """Parse a PDF file using LlamaParse API.

    Splits the parsed markdown output into sections by headings,
    creating one ParsedDocument per section/page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        List of parsed documents from the PDF.

    Raises:
        RuntimeError: If LLAMA_CLOUD_API_KEY is not set.
    """
    api_key = os.environ.get("LLAMA_CLOUD_API_KEY")
    if not api_key:
        msg = "LLAMA_CLOUD_API_KEY environment variable is required for PDF parsing"
        raise RuntimeError(msg)

    from llama_cloud import LlamaCloud

    client = LlamaCloud(api_key=api_key)
    result = client.parsing.parse(
        tier="fast",
        version="latest",
        upload_file=file_path,
        verbose=False,
    )

    markdown_text = result.markdown_full or result.text_full or ""
    if not markdown_text:
        logger.warning("No text extracted from PDF: %s", file_path.name)
        return []

    docs = _split_markdown_into_sections(markdown_text, file_path.name)
    logger.info("Parsed %d documents from PDF: %s", len(docs), file_path.name)
    return docs


def _split_markdown_into_sections(
    markdown: str, source_name: str
) -> list[ParsedDocument]:
    """Split markdown text into sections based on headings.

    Args:
        markdown: Full markdown text.
        source_name: Source file name for metadata.

    Returns:
        List of parsed documents, one per section.
    """
    lines = markdown.split("\n")
    sections: list[tuple[str, list[str]]] = []
    current_title = source_name
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            if current_lines:
                sections.append((current_title, current_lines))
                current_lines = []
            current_title = stripped.lstrip("#").strip() or source_name
        current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    docs: list[ParsedDocument] = []
    for i, (title, section_lines) in enumerate(sections):
        text = "\n".join(section_lines).strip()
        if not text:
            continue
        docs.append(
            ParsedDocument(
                id=f"{source_name}-s{i + 1}",
                title=title,
                text=text,
                metadata={"source": source_name, "section": i + 1},
            )
        )
    return docs


def parse_file(file_path: str | Path) -> list[ParsedDocument]:
    """Parse a single corpus file by dispatching on file extension.

    Args:
        file_path: Path to the file (CSV or PDF).

    Returns:
        List of parsed documents from the file.

    Raises:
        ValueError: If file extension is not supported.
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext == ".csv":
        return _parse_csv(path)
    if ext == ".pdf":
        return _parse_pdf(path)
    msg = f"Unsupported file type: {ext}. Expected .csv or .pdf"
    raise ValueError(msg)


def parse_corpus(corpus_dir: str | Path) -> list[ParsedDocument]:
    """Parse all CSV and PDF files in a directory.

    Args:
        corpus_dir: Path to directory containing corpus files.

    Returns:
        Combined list of parsed documents from all files.
    """
    directory = Path(corpus_dir)
    all_docs: list[ParsedDocument] = []
    supported = {".csv", ".pdf"}

    for file_path in sorted(directory.iterdir()):
        if file_path.suffix.lower() in supported:
            all_docs.extend(parse_file(file_path))

    logger.info("Parsed %d total documents from %s", len(all_docs), directory)
    return all_docs


def save_parsed(docs: list[ParsedDocument], output_dir: str | Path) -> Path:
    """Save parsed documents to a JSON file for reuse across iterations.

    Args:
        docs: List of parsed documents to save.
        output_dir: Directory to save the parsed output.

    Returns:
        Path to the saved JSON file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    output_file = out / "parsed_documents.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump([d.to_dict() for d in docs], f, indent=2)
    logger.info("Saved %d parsed documents to %s", len(docs), output_file)
    return output_file


def load_parsed(output_dir: str | Path) -> list[ParsedDocument]:
    """Load previously parsed documents from JSON.

    Args:
        output_dir: Directory containing parsed_documents.json.

    Returns:
        List of parsed documents.

    Raises:
        FileNotFoundError: If parsed_documents.json does not exist.
    """
    input_file = Path(output_dir) / "parsed_documents.json"
    with open(input_file, encoding="utf-8") as f:
        data: list[dict[str, Any]] = json.load(f)
    return [ParsedDocument.from_dict(d) for d in data]
