"""Tests for RAGSystem memory query branch and history trimming.
@author: Sebastian Silva & Aarti Dashore
Seattle University, ARIN 5360
@version: 4.0.0+w26
"""

from unittest.mock import Mock

import pytest

from retrieval.rag import RAGSystem


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_doc(text="content", source="test.txt", doc_id="1", score=0.9):
    return {"id": doc_id, "text": text, "metadata": {"source": source}, "score": score}


@pytest.fixture
def mock_retriever():
    r = Mock()
    r.search.return_value = [make_doc()]
    return r


@pytest.fixture
def mock_llm():
    llm = Mock()
    llm.generate.return_value = "Memory answer."
    llm.is_available.return_value = True
    return llm


# ---------------------------------------------------------------------------
# Memory query branch (lines 101-132 in rag.py)
# ---------------------------------------------------------------------------


class TestMemoryQueryBranch:
    """_is_memory_query == True should skip retrieval and use MEMORY_SYSTEM_PROMPT."""

    def test_memory_query_skips_retriever(self, mock_retriever, mock_llm):
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        rag.query("what did we discuss?")
        mock_retriever.search.assert_not_called()

    def test_memory_query_returns_no_sources(self, mock_retriever, mock_llm):
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        result = rag.query("what did we discuss?")
        assert result["sources"] == []

    def test_memory_query_n_docs_zero(self, mock_retriever, mock_llm):
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        result = rag.query("what did we discuss?")
        assert result["n_docs_retrieved"] == 0

    def test_memory_query_calls_llm(self, mock_retriever, mock_llm):
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        rag.query("what did we discuss?")
        mock_llm.generate.assert_called_once()

    def test_memory_query_answer_returned(self, mock_retriever, mock_llm):
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        result = rag.query("what did we discuss?")
        assert result["answer"] == "Memory answer."

    def test_memory_query_no_error_key_on_success(self, mock_retriever, mock_llm):
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        result = rag.query("what did we discuss?")
        assert "error" not in result

    def test_memory_query_with_history(self, mock_retriever, mock_llm):
        """History should be passed to the LLM for memory queries."""
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        history = [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "what did we discuss?"},
        ]
        rag.query("what did we discuss?", conversation_history=history)

        call_kwargs = mock_llm.generate.call_args[1]
        conv = call_kwargs.get("conversation_history", [])
        # History should be passed (minus the current user turn)
        assert any(m["content"] == "first question" for m in conv)

    def test_memory_query_timeout_returns_error_key(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("timed out")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        result = rag.query("what did we discuss?")
        assert result.get("error") == "timeout"

    def test_memory_query_llm_error_returns_error_key(self, mock_retriever, mock_llm):
        mock_llm.generate.side_effect = RuntimeError("LLM request failed with status 502")
        rag = RAGSystem(retriever=mock_retriever, llm_client=mock_llm)
        result = rag.query("what did we discuss?")
        assert result.get("error") == "timeout" or result.get("error") is not None


# ---------------------------------------------------------------------------
# _trim_history in rag.py (lines 197-199)
# ---------------------------------------------------------------------------


class TestRagTrimHistory:
    """RAGSystem._trim_history trims oldest pairs in-place."""

    def setup_method(self):
        self.rag = RAGSystem(retriever=Mock(), llm_client=Mock())

    def _pairs(self, n):
        h = []
        for i in range(n):
            h += [
                {"role": "user", "content": "q" * 200},
                {"role": "assistant", "content": "a" * 200},
            ]
        return h

    def test_short_history_not_trimmed(self):
        h = self._pairs(1)
        result = self.rag._trim_history(h, max_tokens=1000)
        assert len(result) == 2

    def test_long_history_trimmed(self):
        h = self._pairs(10)
        result = self.rag._trim_history(h, max_tokens=50)
        assert len(result) < 20

    def test_trim_preserves_most_recent(self):
        h = [
            {"role": "user", "content": "old " * 100},
            {"role": "assistant", "content": "old_ans " * 100},
            {"role": "user", "content": "recent"},
            {"role": "assistant", "content": "recent_ans"},
        ]
        result = self.rag._trim_history(h, max_tokens=10)
        contents = [m["content"] for m in result]
        assert "recent" in contents

    def test_empty_history(self):
        assert self.rag._trim_history([]) == []

    def test_count_tokens_rough_estimate(self):
        h = [{"role": "user", "content": "a" * 400}]
        # 400 chars / 4 = 100 tokens
        assert self.rag._count_tokens(h) == 100


# ---------------------------------------------------------------------------
# _is_memory_query on RAGSystem
# ---------------------------------------------------------------------------


class TestRagIsMemoryQuery:
    """RAGSystem._is_memory_query matches its keyword list."""

    def setup_method(self):
        self.rag = RAGSystem(retriever=Mock(), llm_client=Mock())

    def test_we_talked(self):
        assert self.rag._is_memory_query("we talked about AI earlier") is True

    def test_summarize_our(self):
        assert self.rag._is_memory_query("can you summarize our conversation?") is True

    def test_first_question(self):
        assert self.rag._is_memory_query("what was my first question?") is True

    def test_normal_question_false(self):
        assert self.rag._is_memory_query("explain gradient descent") is False

    def test_empty_false(self):
        assert self.rag._is_memory_query("") is False


# ---------------------------------------------------------------------------
# _format_sources (line 248)
# ---------------------------------------------------------------------------


class TestFormatSources:
    def setup_method(self):
        self.rag = RAGSystem(retriever=Mock(), llm_client=Mock())

    def test_formats_correctly(self):
        docs = [make_doc("text here", source="src.txt", doc_id="abc", score=0.8)]
        result = self.rag._format_sources(docs)
        assert result[0]["id"] == "abc"
        assert result[0]["text"] == "text here"
        assert result[0]["metadata"]["source"] == "src.txt"
        assert result[0]["score"] == 0.8

    def test_empty_list(self):
        assert self.rag._format_sources([]) == []

    def test_missing_score_defaults_none(self):
        doc = {"id": "1", "text": "t", "metadata": {}}  # no score key
        result = self.rag._format_sources([doc])
        assert result[0]["score"] is None
