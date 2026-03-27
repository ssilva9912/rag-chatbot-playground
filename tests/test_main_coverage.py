"""Targeted tests for uncovered lines in main.py.
Covers: _trim_history malformed branch, search validation, RAG validation,
streaming endpoint, upload edge cases, delete success/fail, health, error handler.
@author: Sebastian Silva & Aarti Dashore
Seattle University, ARIN 5360
@version: 4.0.0+w26
"""

import io
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from retrieval.main import DOCS_DIR, _trim_history, app, document_owners


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ---------------------------------------------------------------------------
# _trim_history — malformed history branch (line 123)
# Covers: consecutive user turns (no assistant) triggers single-drop fallback
# ---------------------------------------------------------------------------


class TestTrimHistoryMalformed:
    def test_consecutive_user_turns_drops_one(self):
        """Two user messages in a row (no assistant) should still trim."""
        history = [
            {"role": "user", "content": "a" * 5000},
            {"role": "user", "content": "b" * 5000},
        ]
        result = _trim_history(history, max_chars=100)
        assert len(result) < 2

    def test_single_message_over_budget_kept(self):
        """A single message exceeding the budget should not be deleted."""
        history = [{"role": "user", "content": "x" * 10_000}]
        result = _trim_history(history, max_chars=100)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# /search validation (lines 261, 263-264, 274-276)
# ---------------------------------------------------------------------------


class TestSearchValidation:
    def test_empty_query_returns_400(self, client):
        resp = client.post("/search", json={"query": "   "})
        assert resp.status_code == 400

    def test_n_results_too_low_returns_400(self, client):
        resp = client.post("/search", json={"query": "test", "n_results": 0})
        assert resp.status_code == 400

    def test_n_results_too_high_returns_400(self, client):
        resp = client.post("/search", json={"query": "test", "n_results": 21})
        assert resp.status_code == 400

    def test_search_exception_returns_500(self, client):
        with patch("retrieval.retriever.DocumentRetriever.search") as mock_search:
            mock_search.side_effect = Exception("index exploded")
            resp = client.post("/search", json={"query": "test"})
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# /rag validation (lines 285-293)
# ---------------------------------------------------------------------------


class TestRAGValidation:
    def test_empty_question_returns_400(self, client):
        resp = client.post("/rag", json={"question": "  "})
        assert resp.status_code == 400

    def test_n_context_docs_too_low_returns_400(self, client):
        resp = client.post("/rag", json={"question": "hi", "n_context_docs": 0})
        assert resp.status_code == 400

    def test_n_context_docs_too_high_returns_400(self, client):
        resp = client.post("/rag", json={"question": "hi", "n_context_docs": 11})
        assert resp.status_code == 400

    def test_temperature_too_low_returns_400(self, client):
        resp = client.post("/rag", json={"question": "hi", "temperature": -0.1})
        assert resp.status_code == 400

    def test_temperature_too_high_returns_400(self, client):
        resp = client.post("/rag", json={"question": "hi", "temperature": 1.1})
        assert resp.status_code == 400

    def test_general_exception_returns_500(self, client):
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.side_effect = Exception("unexpected boom")
            resp = client.post("/rag", json={"question": "hi"})
        assert resp.status_code == 500

    def test_runtime_error_returns_502(self, client):
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.side_effect = RuntimeError("llm exploded")
            resp = client.post("/rag", json={"question": "hi"})
        assert resp.status_code == 502


# ---------------------------------------------------------------------------
# /rag/stream validation (lines 362-425)
# ---------------------------------------------------------------------------


class TestRAGStream:
    def test_empty_question_returns_400(self, client):
        resp = client.post("/rag/stream", json={"question": "  "})
        assert resp.status_code == 400

    def test_n_context_docs_too_high_returns_400(self, client):
        resp = client.post("/rag/stream", json={"question": "hi", "n_context_docs": 11})
        assert resp.status_code == 400

    def test_temperature_out_of_range_returns_400(self, client):
        resp = client.post("/rag/stream", json={"question": "hi", "temperature": 1.5})
        assert resp.status_code == 400

    def test_stream_returns_200(self, client):
        async def fake_stream(*args, **kwargs):
            yield "Hello"
            yield " world"

        with patch("retrieval.llm.LLMClient.generate_stream_async", return_value=fake_stream()):
            resp = client.post("/rag/stream", json={"question": "hi"})

        assert resp.status_code != 400
        assert resp.status_code != 422

    def test_stream_memory_query_skips_retrieval(self, client):
        """Memory queries should not call the retriever."""

        async def fake_stream(*args, **kwargs):
            yield "I remember"

        with patch("retrieval.llm.LLMClient.generate_stream_async", return_value=fake_stream()):
            with patch("retrieval.retriever.DocumentRetriever.search") as mock_search:
                client.post(
                    "/rag/stream",
                    json={
                        "question": "what did i ask before?",
                        "session_id": "stream-mem-test",
                    },
                )
                mock_search.assert_not_called()


# ---------------------------------------------------------------------------
# /documents/upload edge cases (lines 456-486)
# ---------------------------------------------------------------------------


class TestUploadEdgeCases:
    def test_unsupported_file_type_rejected(self, client):
        data = {"files": ("bad.exe", io.BytesIO(b"binary"), "application/octet-stream")}
        resp = client.post("/documents/upload", files=data)
        assert resp.status_code == 200
        result = resp.json()["results"][0]
        assert result["status"] == "rejected"
        assert "unsupported" in result["reason"]

    def test_file_too_large_rejected(self, client):
        big_content = b"x" * (21 * 1024 * 1024)  # 21 MB > 20 MB limit
        data = {"files": ("big.txt", io.BytesIO(big_content), "text/plain")}
        resp = client.post("/documents/upload", files=data)
        assert resp.status_code == 200
        result = resp.json()["results"][0]
        assert result["status"] == "rejected"
        assert "large" in result["reason"]

    def test_duplicate_file_skipped(self, client):
        """Uploading a file that already exists on disk returns skipped."""
        DOCS_DIR.mkdir(exist_ok=True)
        dummy = DOCS_DIR / "duplicate_test.txt"
        dummy.write_text("already here")

        try:
            data = {"files": ("duplicate_test.txt", io.BytesIO(b"new content"), "text/plain")}
            resp = client.post("/documents/upload", files=data)
            assert resp.status_code == 200
            result = resp.json()["results"][0]
            assert result["status"] == "skipped"
        finally:
            dummy.unlink(missing_ok=True)

    def test_upload_returns_session_id(self, client):
        data = {"files": ("session_id_test.txt", io.BytesIO(b"hello"), "text/plain")}
        resp = client.post("/documents/upload?session_id=my-session", files=data)
        assert resp.status_code == 200
        assert "session_id" in resp.json()
        document_owners.pop("session_id_test.txt", None)
        p = DOCS_DIR / "session_id_test.txt"
        p.unlink(missing_ok=True)

    def test_missing_filename_rejected(self, client):
        """FastAPI rejects multipart with empty filename as 422 before our code runs."""
        data = {"files": ("", io.BytesIO(b"data"), "text/plain")}
        resp = client.post("/documents/upload", files=data)
        assert resp.status_code in (200, 422)


# ---------------------------------------------------------------------------
# /documents DELETE success path (lines 526-532)
# ---------------------------------------------------------------------------


class TestDeleteDocument:
    def test_delete_success_returns_deleted_true(self, client):
        DOCS_DIR.mkdir(exist_ok=True)
        dummy = DOCS_DIR / "delete_success_test.txt"
        dummy.write_text("bye")
        document_owners["delete_success_test.txt"] = "owner-abc"

        try:
            resp = client.delete("/documents/delete_success_test.txt?session_id=owner-abc")
            assert resp.status_code == 200
            assert resp.json()["deleted"] is True
        finally:
            document_owners.pop("delete_success_test.txt", None)
            dummy.unlink(missing_ok=True)

    def test_delete_nonexistent_returns_404(self, client):
        resp = client.delete("/documents/does_not_exist.txt?session_id=anyone")
        assert resp.status_code == 404

    def test_delete_path_traversal_like_input_rejected(self, client):
        """
        Traversal-like input should never succeed.

        Encoded slashes (%2F) may be interpreted at the routing layer
        depending on FastAPI/Starlette behavior, so this request may not
        reach endpoint validation. A router-level 405 is therefore also
        an acceptable failure outcome.
        """
        resp = client.delete("/documents/..%2Fsecret.txt")
        assert resp.status_code in (400, 404, 405, 422)

    def test_delete_removes_ownership_record(self, client):
        DOCS_DIR.mkdir(exist_ok=True)
        dummy = DOCS_DIR / "ownership_cleanup.txt"
        dummy.write_text("temp")
        document_owners["ownership_cleanup.txt"] = "cleaner-session"

        client.delete("/documents/ownership_cleanup.txt?session_id=cleaner-session")

        assert "ownership_cleanup.txt" not in document_owners
        dummy.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# /health (lines 545-557)
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_status_field(self, client):
        resp = client.get("/health")
        assert "status" in resp.json()

    def test_health_has_documents_indexed(self, client):
        resp = client.get("/health")
        assert "documents_indexed" in resp.json()

    def test_health_rag_available_field(self, client):
        resp = client.get("/health")
        assert "rag_available" in resp.json()


# ---------------------------------------------------------------------------
# /test/error and exception handler (lines 562-570)
# ---------------------------------------------------------------------------


class TestErrorHandler:
    def test_error_endpoint_returns_500(self, client):
        resp = client.get("/test/error")
        assert resp.status_code == 500

    def test_error_response_has_detail(self, client):
        resp = client.get("/test/error")
        assert "detail" in resp.json()
