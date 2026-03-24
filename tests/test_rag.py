"""Tests for the RAG system module.
@author: Aarti Dashore, Sebastian Silva Arcos
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid
=190380
@version: 4.0.0+w26
"""

# ── Additions to test_rag.py ──────────────────────────────────────────────────
# Paste these classes below the existing TestReadyState class.
# They cover the retrieval-failure and LLM-error fallback paths added in rag.py.
from unittest.mock import Mock

import pytest

from retrieval.rag import RAGSystem


def make_doc(text: str, source: str = "test.txt", score: float = 0.9, doc_id: str = "1"):
    return {"id": doc_id, "text": text, "metadata": {"source": source}, "score": score}


@pytest.fixture
def mock_retriever():
    retriever = Mock()
    retriever.search.return_value = [
        make_doc("The sky is blue.", source="facts.txt", doc_id="1"),
    ]
    return retriever


@pytest.fixture
def mock_llm():
    llm = Mock()
    llm.generate.return_value = "Generated answer."
    llm.is_available.return_value = True
    return llm


class TestRetrievalFailureFallback:
    def test_retrieval_exception_returns_dict(self, mock_retriever, mock_llm):
        mock_retriever.search.side_effect = Exception("index error")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("What is the sky?")
        assert isinstance(result, dict)

    def test_retrieval_exception_sets_error_key(self, mock_retriever, mock_llm):
        mock_retriever.search.side_effect = Exception("index error")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("What is the sky?")
        assert result.get("error") == "retrieval_failed"

    def test_retrieval_exception_answer_is_user_friendly(self, mock_retriever, mock_llm):
        mock_retriever.search.side_effect = Exception("index error")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("What is the sky?")
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    def test_retrieval_exception_sources_empty(self, mock_retriever, mock_llm):
        mock_retriever.search.side_effect = Exception("index error")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("What is the sky?")
        assert result["sources"] == []

    def test_retrieval_exception_llm_not_called(self, mock_retriever, mock_llm):
        mock_retriever.search.side_effect = Exception("index error")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        rag.query("What is the sky?")
        mock_llm.generate.assert_not_called()


class TestLLMTimeoutFallback:
    def test_timeout_returns_dict(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("Request to LLM timed out after 30 seconds.")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("question")
        assert isinstance(result, dict)

    def test_timeout_sets_error_key(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("Request to LLM timed out after 30 seconds.")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("question")
        assert result.get("error") == "timeout"

    def test_timeout_answer_mentions_retry(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("Request to LLM timed out after 30 seconds.")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("question")
        assert "try again" in result["answer"].lower()

    def test_timeout_sources_still_returned(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("Request to LLM timed out after 30 seconds.")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("question")
        assert isinstance(result["sources"], list)
        assert len(result["sources"]) > 0


class TestLLMErrorFallback:
    def test_llm_error_returns_dict(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("LLM request failed with status 502")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("question")
        assert isinstance(result, dict)

    def test_llm_error_sets_error_key(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("LLM request failed with status 502")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("question")
        assert result.get("error") == "llm_error"

    def test_llm_error_answer_is_user_friendly(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("LLM request failed with status 502")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("question")
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    def test_successful_query_has_no_error_key(self, mock_retriever, mock_llm):
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

        result = rag.query("question")
        assert "error" not in result


# 🔥 NEW TESTS FOR COVERAGE


def test_query_no_documents_returns_fallback(mock_llm):
    retriever = Mock()
    retriever.search.return_value = []

    rag = RAGSystem(retriever=retriever, llm_client=mock_llm)

    result = rag.query("question")

    assert isinstance(result, dict)
    assert "answer" in result
    assert isinstance(result["sources"], list)


def test_llm_not_available_fallback(mock_retriever):
    llm = Mock()
    llm.is_available.return_value = False

    rag = RAGSystem(retriever=mock_retriever, llm_client=llm)

    result = rag.query("question")

    assert isinstance(result, dict)
    assert "answer" in result


def test_multiple_documents_sources_extracted(mock_llm):
    retriever = Mock()
    retriever.search.return_value = [
        make_doc("Doc1", source="a.txt", doc_id="1"),
        make_doc("Doc2", source="b.txt", doc_id="2"),
    ]

    rag = RAGSystem(retriever=retriever, llm_client=mock_llm)

    result = rag.query("question")

    assert len(result["sources"]) == 2


def test_llm_called_with_context(mock_retriever, mock_llm):
    rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)

    rag.query("question")

    mock_llm.generate.assert_called_once()


def test_empty_document_text_handled(mock_llm):
    retriever = Mock()
    retriever.search.return_value = [
        make_doc("", source="empty.txt", doc_id="1")
    ]

    rag = RAGSystem(retriever=retriever, llm_client=mock_llm)

    result = rag.query("question")

    assert isinstance(result, dict)