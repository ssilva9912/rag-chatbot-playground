"""
Simple unit tests for the DocumentRetriever class.

@author: Kevin Lundeen
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid
=190380
@version: 3.0.0+w26
"""
# ── Additions to test_retriever.py ───────────────────────────────────────────
# Paste these classes below the existing test_with_chunks function.
# They cover the graceful-degradation paths added in the enhanced retriever.py.

import logging
from unittest.mock import MagicMock

import pytest

from retrieval.retriever import DocumentRetriever


@pytest.fixture
def sample_directory(tmp_path):
    (tmp_path / "doc1.txt").write_text(
        "Python is a programming language", encoding="utf-8"
    )
    (tmp_path / "doc2.txt").write_text(
        "Machine learning uses neural networks", encoding="utf-8"
    )
    (tmp_path / "doc3.txt").write_text(
        "Vector databases store embeddings", encoding="utf-8"
    )
    return str(tmp_path)


@pytest.fixture
def indexed_retriever(sample_directory):
    """Return a retriever with documents already indexed."""
    retriever = DocumentRetriever()
    retriever.index_documents(sample_directory)
    return retriever


class TestHybridSearchDegradation:
    """Hybrid search failure should fall back to semantic results, not raise."""

    def test_hybrid_failure_falls_back_silently(self, indexed_retriever):
        indexed_retriever.hybrid_searcher.search = MagicMock(
            side_effect=Exception("BM25 exploded")
        )

        results = indexed_retriever.search("Python", n_results=2)

        assert isinstance(results, list)
        assert len(results) > 0

    def test_hybrid_failure_logs_warning(self, indexed_retriever, caplog):
        indexed_retriever.hybrid_searcher.search = MagicMock(
            side_effect=Exception("BM25 exploded")
        )

        with caplog.at_level(logging.WARNING, logger="retrieval.retriever"):
            indexed_retriever.search("Python", n_results=2)

        assert any("hybrid" in record.message.lower() for record in caplog.records)


class TestRerankerDegradation:
    """Reranker failure should fall back to unreranked results, not raise."""

    def test_reranker_failure_falls_back_silently(self, indexed_retriever):
        indexed_retriever.reranker.rerank = MagicMock(
            side_effect=Exception("cross-encoder crashed")
        )

        results = indexed_retriever.search("Python", n_results=2)

        assert isinstance(results, list)
        assert len(results) > 0

    def test_reranker_failure_logs_warning(self, indexed_retriever, caplog):
        indexed_retriever.reranker.rerank = MagicMock(
            side_effect=Exception("cross-encoder crashed")
        )

        with caplog.at_level(logging.WARNING, logger="retrieval.retriever"):
            indexed_retriever.search("Python", n_results=2)

        assert any("rerank" in record.message.lower() for record in caplog.records)


class TestIndexDocumentsErrorLogging:
    """index_documents failure should log an error and re-raise."""

    def test_index_failure_reraises(self):
        retriever = DocumentRetriever()

        with pytest.raises(Exception):
            retriever.index_documents("/nonexistent/path/that/does/not/exist")

    def test_index_failure_logs_error(self, caplog):
        retriever = DocumentRetriever()

        with caplog.at_level(logging.ERROR, logger="retrieval.retriever"):
            with pytest.raises(Exception):
                retriever.index_documents("/nonexistent/path/that/does/not/exist")

        assert any("index" in record.message.lower() for record in caplog.records)


class TestIndexFile:
    """Tests for DocumentRetriever.index_file()."""

    def test_index_txt_file_returns_chunk_count(self, tmp_path):
        file_path = tmp_path / "sample.txt"
        file_path.write_text(
            "Python is great for data science and machine learning",
            encoding="utf-8",
        )

        retriever = DocumentRetriever()
        count = retriever.index_file(str(file_path))

        assert count > 0

    def test_index_file_marks_retriever_as_indexed(self, tmp_path):
        file_path = tmp_path / "sample.txt"
        file_path.write_text("some content here", encoding="utf-8")

        retriever = DocumentRetriever()
        assert not retriever._indexed

        retriever.index_file(str(file_path))

        assert retriever._indexed

    def test_index_file_increases_document_count(self, tmp_path):
        file_path = tmp_path / "sample.txt"
        file_path.write_text("some content for indexing", encoding="utf-8")

        retriever = DocumentRetriever()
        before = retriever.document_count

        retriever.index_file(str(file_path))

        assert retriever.document_count > before

    def test_index_file_unsupported_type_raises(self, tmp_path):
        file_path = tmp_path / "sample.docx"
        file_path.write_bytes(b"fake docx content")

        retriever = DocumentRetriever()

        with pytest.raises(ValueError, match="Unsupported file type"):
            retriever.index_file(str(file_path))

    def test_index_file_empty_txt_returns_zero(self, tmp_path):
        file_path = tmp_path / "empty.txt"
        file_path.write_text("", encoding="utf-8")

        retriever = DocumentRetriever()
        count = retriever.index_file(str(file_path))

        assert count == 0

    def test_index_file_logs_error_on_failure(self, caplog):
        retriever = DocumentRetriever()

        with caplog.at_level(logging.WARNING):
            result = retriever.index_file("/nonexistent/file.txt")

        assert result in (0, None)
        assert any(
            "fail" in record.message.lower() or "error" in record.message.lower()
            for record in caplog.records
        )