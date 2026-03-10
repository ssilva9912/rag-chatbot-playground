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
from unittest.mock import MagicMock, patch

import pytest

from retrieval.retriever import DocumentRetriever


@pytest.fixture
def indexed_retriever(sample_directory):
    """Return a retriever with documents already indexed."""
    r = DocumentRetriever()
    r.index_documents(sample_directory)
    return r


@pytest.fixture
def sample_directory(tmp_path):
    (tmp_path / "doc1.txt").write_text("Python is a programming language")
    (tmp_path / "doc2.txt").write_text("Machine learning uses neural networks")
    (tmp_path / "doc3.txt").write_text("Vector databases store embeddings")
    return str(tmp_path)


class TestHybridSearchDegradation:
    """Hybrid search failure should fall back to semantic results, not raise."""

    def test_hybrid_failure_falls_back_silently(self, indexed_retriever):
        indexed_retriever.hybrid_searcher.search = MagicMock(side_effect=Exception("BM25 exploded"))
        results = indexed_retriever.search("Python", n_results=2)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_hybrid_failure_logs_warning(self, indexed_retriever, caplog):
        indexed_retriever.hybrid_searcher.search = MagicMock(side_effect=Exception("BM25 exploded"))
        with caplog.at_level(logging.WARNING, logger="retrieval.retriever"):
            indexed_retriever.search("Python", n_results=2)

        assert any("hybrid" in r.message.lower() for r in caplog.records)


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

        assert any("rerank" in r.message.lower() for r in caplog.records)


class TestIndexDocumentsErrorLogging:
    """index_documents failure should log an error and re-raise."""

    def test_index_failure_reraises(self, tmp_path):
        r = DocumentRetriever()
        with pytest.raises(Exception):
            r.index_documents("/nonexistent/path/that/does/not/exist")

    def test_index_failure_logs_error(self, tmp_path, caplog):
        r = DocumentRetriever()
        with caplog.at_level(logging.ERROR, logger="retrieval.retriever"):
            with pytest.raises(Exception):
                r.index_documents("/nonexistent/path/that/does/not/exist")

        assert any("index" in r.message.lower() for r in caplog.records)
