"""Tests for the text splitter module."""

from __future__ import annotations

from unittest.mock import patch

from index_pipeline.config import IndexPipelineConfig
from index_pipeline.parser import ParsedDocument
from index_pipeline.splitter import Chunk, split


def _make_doc(text: str, doc_id: str = "doc-1", title: str = "Test") -> ParsedDocument:
    return ParsedDocument(id=doc_id, title=title, text=text, metadata={"source": "test.csv", "section": 1})


class TestFixedStrategy:
    """Tests for the fixed splitting strategy."""

    def test_splits_long_text(self) -> None:
        config = IndexPipelineConfig(split_strategy="fixed", chunk_size=50, chunk_overlap=10)
        doc = _make_doc("a" * 120)
        chunks = split([doc], config)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.text) <= 50

    def test_short_text_single_chunk(self) -> None:
        config = IndexPipelineConfig(split_strategy="fixed", chunk_size=500, chunk_overlap=0)
        doc = _make_doc("Hello world.")
        chunks = split([doc], config)
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world."

    def test_metadata_preserved(self) -> None:
        config = IndexPipelineConfig(split_strategy="fixed", chunk_size=500, chunk_overlap=0)
        doc = _make_doc("Some text.", doc_id="abc")
        chunks = split([doc], config)
        assert chunks[0].metadata["source"] == "abc"
        assert chunks[0].metadata["position"] == 0


class TestRecursiveStrategy:
    """Tests for the recursive splitting strategy."""

    def test_splits_on_separators(self) -> None:
        config = IndexPipelineConfig(split_strategy="recursive", chunk_size=50, chunk_overlap=0)
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph that is longer."
        doc = _make_doc(text)
        chunks = split([doc], config)
        assert len(chunks) >= 2

    def test_respects_chunk_size(self) -> None:
        config = IndexPipelineConfig(split_strategy="recursive", chunk_size=30, chunk_overlap=5)
        doc = _make_doc("Word " * 50)
        chunks = split([doc], config)
        for chunk in chunks:
            assert len(chunk.text) <= 30 + 10  # some tolerance for word boundaries


class TestHeadingBasedStrategy:
    """Tests for the heading-based splitting strategy."""

    def test_splits_on_headings(self) -> None:
        config = IndexPipelineConfig(split_strategy="heading-based", chunk_size=500, chunk_overlap=0)
        text = "# Section 1\nContent one.\n# Section 2\nContent two."
        doc = _make_doc(text)
        chunks = split([doc], config)
        assert len(chunks) == 2
        assert "Section 1" in chunks[0].text
        assert "Section 2" in chunks[1].text

    def test_large_section_further_split(self) -> None:
        config = IndexPipelineConfig(split_strategy="heading-based", chunk_size=50, chunk_overlap=0)
        text = "# Big Section\n" + "word " * 100
        doc = _make_doc(text)
        chunks = split([doc], config)
        assert len(chunks) > 1

    def test_no_headings_single_chunk(self) -> None:
        config = IndexPipelineConfig(split_strategy="heading-based", chunk_size=500, chunk_overlap=0)
        doc = _make_doc("Just plain text with no headings.")
        chunks = split([doc], config)
        assert len(chunks) == 1

    def test_text_before_first_heading(self) -> None:
        config = IndexPipelineConfig(split_strategy="heading-based", chunk_size=500, chunk_overlap=0)
        text = "Preamble text.\n# Heading\nBody text."
        doc = _make_doc(text)
        chunks = split([doc], config)
        assert len(chunks) == 2
        assert "Preamble" in chunks[0].text


class TestSemanticStrategy:
    """Tests for the semantic splitting strategy."""

    def test_single_sentence_doc(self) -> None:
        config = IndexPipelineConfig(split_strategy="semantic", chunk_size=500, chunk_overlap=0)
        doc = _make_doc("Just one sentence.")
        # Mock embeddings since we don't want to call OpenAI in tests
        with patch("index_pipeline.splitter._embed_sentences") as mock_embed:
            mock_embed.return_value = [[0.1] * 10]
            chunks = split([doc], config)
        assert len(chunks) == 1

    def test_multiple_sentences_with_break(self) -> None:
        config = IndexPipelineConfig(split_strategy="semantic", chunk_size=500, chunk_overlap=0)
        text = "Cats are pets. Dogs are pets. The economy of France is complex."
        doc = _make_doc(text)
        # Similar embeddings for pet sentences, different for economy
        pet_emb = [1.0, 0.0, 0.0, 0.0, 0.0]
        econ_emb = [0.0, 0.0, 0.0, 0.0, 1.0]
        with patch("index_pipeline.splitter._embed_sentences") as mock_embed:
            mock_embed.return_value = [pet_emb, pet_emb, econ_emb]
            chunks = split([doc], config)
        # Should produce at least 2 chunks (pets vs economy)
        assert len(chunks) >= 2


class TestUnknownStrategy:
    """Test error handling for unknown strategies."""

    def test_raises_for_unknown(self) -> None:
        config = IndexPipelineConfig(split_strategy="unknown", chunk_size=100, chunk_overlap=0)
        doc = _make_doc("text")
        try:
            split([doc], config)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "unknown" in str(e).lower()


class TestChunkDataclass:
    """Tests for the Chunk dataclass."""

    def test_default_metadata(self) -> None:
        chunk = Chunk(text="hello")
        assert chunk.metadata == {}

    def test_custom_metadata(self) -> None:
        chunk = Chunk(text="hello", metadata={"source": "test", "position": 0})
        assert chunk.metadata["source"] == "test"


class TestMultipleDocuments:
    """Tests for splitting multiple documents."""

    def test_chunks_from_all_docs(self) -> None:
        config = IndexPipelineConfig(split_strategy="fixed", chunk_size=500, chunk_overlap=0)
        docs = [_make_doc("Text one.", doc_id="d1"), _make_doc("Text two.", doc_id="d2")]
        chunks = split(docs, config)
        assert len(chunks) == 2
        sources = {c.metadata["source"] for c in chunks}
        assert sources == {"d1", "d2"}
