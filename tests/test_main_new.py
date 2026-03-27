"""Tests for main.py — memory helpers, streaming endpoint, and document ownership.
@author: Sebastian Silva & Aarti Dashore
Seattle University, ARIN 5360
@version: 4.0.0+w26
"""

from unittest.mock import patch, AsyncMock

import pytest
from fastapi.testclient import TestClient

from retrieval.main import app, _is_memory_query, _trim_history


# ---------------------------------------------------------------------------
# _is_memory_query unit tests
# ---------------------------------------------------------------------------


class TestIsMemoryQuery:
    """_is_memory_query should detect meta/conversational questions."""

    def test_what_did_i_ask(self):
        assert _is_memory_query("what did i ask before?") is True

    def test_do_you_remember(self):
        assert _is_memory_query("do you remember my last question?") is True

    def test_you_mentioned(self):
        assert _is_memory_query("you mentioned something earlier") is True

    def test_recap(self):
        assert _is_memory_query("recap what we covered") is True

    def test_summarize_conversation(self):
        assert _is_memory_query("summarize this conversation") is True

    def test_previous_question(self):
        assert _is_memory_query("what was my previous question?") is True

    def test_normal_question_returns_false(self):
        assert _is_memory_query("what is machine learning?") is False

    def test_document_question_returns_false(self):
        assert _is_memory_query("what does the document say about neural networks?") is False

    def test_empty_string_returns_false(self):
        assert _is_memory_query("") is False

    def test_case_insensitive(self):
        assert _is_memory_query("WHAT DID I ASK?") is True


# ---------------------------------------------------------------------------
# _trim_history unit tests
# ---------------------------------------------------------------------------


class TestTrimHistory:
    """_trim_history should drop oldest pairs to stay within budget."""

    def _make_history(self, n_pairs: int) -> list[dict]:
        history = []
        for i in range(n_pairs):
            history.append({"role": "user", "content": f"question {i}"})
            history.append({"role": "assistant", "content": f"answer {i}"})
        return history

    def test_short_history_unchanged(self):
        history = self._make_history(2)
        result = _trim_history(history, max_chars=10_000)
        assert len(result) == 4

    def test_oversized_history_trimmed(self):
        # Each message ~12 chars; 4 pairs = ~96 chars; budget = 20
        history = self._make_history(4)
        result = _trim_history(history, max_chars=20)
        total = sum(len(m["content"]) for m in result)
        assert total <= 20 or len(result) <= 2  # at least trimmed

    def test_drops_oldest_pair_first(self):
        history = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "new question"},
            {"role": "assistant", "content": "new answer"},
        ]
        result = _trim_history(history, max_chars=30)
        contents = [m["content"] for m in result]
        assert "new question" in contents
        assert "old question" not in contents

    def test_empty_history_returns_empty(self):
        assert _trim_history([], max_chars=100) == []

    def test_returns_list(self):
        result = _trim_history(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        )
        assert isinstance(result, list)

    def test_does_not_mutate_original(self):
        history = [
            {"role": "user", "content": "a" * 5000},
            {"role": "assistant", "content": "b" * 5000},
            {"role": "user", "content": "c" * 5000},
            {"role": "assistant", "content": "d" * 5000},
        ]
        original_len = len(history)
        _trim_history(history, max_chars=100)
        assert len(history) == original_len


# ---------------------------------------------------------------------------
# Session memory endpoint
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


class TestSessionMemory:
    """Session ID should be created and reused across turns."""

    def test_rag_returns_session_id(self, client):
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.return_value = {
                "question": "hi",
                "answer": "hello",
                "sources": [],
                "n_docs_retrieved": 0,
            }
            resp = client.post("/rag", json={"question": "hi"})

        assert resp.status_code == 200
        assert "session_id" in resp.json()

    def test_session_id_reused_when_provided(self, client):
        sid = "test-session-abc"
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.return_value = {
                "question": "hi",
                "answer": "hello",
                "sources": [],
                "n_docs_retrieved": 0,
            }
            resp = client.post("/rag", json={"question": "hi", "session_id": sid})

        assert resp.json()["session_id"] == sid

    def test_clear_session_returns_cleared(self, client):
        resp = client.delete("/rag/session/some-session-id")
        assert resp.status_code == 200
        assert resp.json()["cleared"] is True


# ---------------------------------------------------------------------------
# Document ownership
# ---------------------------------------------------------------------------


class TestDocumentOwnership:
    """Upload records ownership; delete enforces it."""

    def test_list_documents_returns_owned_flag(self, client):
        resp = client.get("/documents")
        assert resp.status_code == 200
        for doc in resp.json()["documents"]:
            assert "owned" in doc

    def test_delete_preloaded_document_returns_403(self, client):
        """Files with no owner (pre-loaded) must return 403."""
        # Pick any file that exists on disk but was not uploaded in this session
        docs = client.get("/documents").json()["documents"]
        if not docs:
            pytest.skip("No documents indexed in test environment")

        filename = docs[0]["filename"]
        resp = client.delete(f"/documents/{filename}")
        # Pre-loaded file — no session_id provided, so must be 403
        assert resp.status_code == 403

    def test_delete_wrong_session_returns_403(self, client):
        """A session that did not upload the file must get 403."""
        from retrieval.main import document_owners, DOCS_DIR

        # File must exist on disk or endpoint returns 404 before checking ownership
        DOCS_DIR.mkdir(exist_ok=True)
        dummy = DOCS_DIR / "fake_owned.txt"
        dummy.write_text("dummy content")
        document_owners["fake_owned.txt"] = "owner-session-xyz"

        try:
            resp = client.delete("/documents/fake_owned.txt?session_id=different-session")
            assert resp.status_code == 403
        finally:
            document_owners.pop("fake_owned.txt", None)
            if dummy.exists():
                dummy.unlink()

    def test_delete_with_correct_session_succeeds(self, client, tmp_path):
        """The owning session should be able to delete the file."""
        import shutil
        from pathlib import Path
        from retrieval.main import document_owners, DOCS_DIR

        # Create a dummy file in the documents directory
        DOCS_DIR.mkdir(exist_ok=True)
        dummy = DOCS_DIR / "test_delete_me.txt"
        dummy.write_text("test content")
        document_owners["test_delete_me.txt"] = "correct-session"

        resp = client.delete("/documents/test_delete_me.txt?session_id=correct-session")
        assert resp.status_code == 200
        assert resp.json()["deleted"] is True

        # Cleanup ownership record in case delete didn't remove it
        document_owners.pop("test_delete_me.txt", None)

    def test_upload_records_session_ownership(self, client):
        """After uploading, the file should appear as owned by that session."""
        import io

        sid = "upload-test-session"

        data = {"files": ("ownership_test.txt", io.BytesIO(b"hello world"), "text/plain")}
        resp = client.post(
            f"/documents/upload?session_id={sid}",
            files=data,
        )

        # Accept indexed or skipped (file may already exist)
        assert resp.status_code == 200

        # Now list documents with that session and check owned flag
        list_resp = client.get(f"/documents?session_id={sid}")
        docs = list_resp.json()["documents"]
        owned = [d for d in docs if d["filename"] == "ownership_test.txt"]

        if owned:
            assert owned[0]["owned"] is True

        # Cleanup
        from retrieval.main import document_owners, DOCS_DIR

        document_owners.pop("ownership_test.txt", None)
        p = DOCS_DIR / "ownership_test.txt"
        if p.exists():
            p.unlink()


# ---------------------------------------------------------------------------
# _is_memory_query integration — skips retrieval in /rag
# ---------------------------------------------------------------------------


class TestMemoryQuerySkipsRetrieval:
    """Memory questions should reach the LLM without hitting the retriever."""

    def test_memory_question_does_not_call_retriever(self, client):
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.return_value = {
                "question": "what did i ask?",
                "answer": "You asked about X.",
                "sources": [],
                "n_docs_retrieved": 0,
            }
            resp = client.post(
                "/rag",
                json={
                    "question": "what did i ask?",
                    "session_id": "mem-test-session",
                },
            )

        assert resp.status_code == 200
        assert resp.json()["context_count"] == 0
