"""
Integration tests for search API.

@author: Kevin Lundeen
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid=190380
@version: 3.0.0+w26
"""

# ── Additions to test_integration.py ─────────────────────────────────────────
# Paste these classes below the existing test_search_invalid_n_results test.
# They cover the new 504/502 status codes and config-driven defaults.

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from retrieval.main import app


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


class TestRAGTimeoutResponse:
    """LLM timeout should surface as HTTP 504 with a user-friendly message."""

    def test_llm_timeout_returns_504(self, client):
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.return_value = {
                "question": "test",
                "answer": "I apologize, but I'm taking too long to respond. Please try again.",
                "sources": [],
                "n_docs_retrieved": 0,
                "error": "timeout",
            }
            response = client.post("/rag", json={"question": "test"})

        assert response.status_code == 504

    def test_llm_timeout_message_is_user_friendly(self, client):
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.return_value = {
                "question": "test",
                "answer": "I apologize, but I'm taking too long to respond. Please try again.",
                "sources": [],
                "n_docs_retrieved": 0,
                "error": "timeout",
            }
            response = client.post("/rag", json={"question": "test"})

        assert "try again" in response.json()["detail"].lower()


class TestRAGLLMErrorResponse:
    """LLM errors (non-timeout) should surface as HTTP 502."""

    def test_llm_error_returns_502(self, client):
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.return_value = {
                "question": "test",
                "answer": "I'm sorry, the language model is currently unavailable.",
                "sources": [],
                "n_docs_retrieved": 0,
                "error": "llm_error",
            }
            response = client.post("/rag", json={"question": "test"})

        assert response.status_code == 502


class TestRAGRetrievalFailureResponse:
    """Retrieval failures should surface as HTTP 502."""

    def test_retrieval_failure_returns_502(self, client):
        with patch("retrieval.rag.RAGSystem.query") as mock_query:
            mock_query.return_value = {
                "question": "test",
                "answer": "I was unable to retrieve relevant documents.",
                "sources": [],
                "n_docs_retrieved": 0,
                "error": "retrieval_failed",
            }
            response = client.post("/rag", json={"question": "test"})

        assert response.status_code == 502


class TestRAGDefaults:
    """RAG endpoint defaults should match config values."""

    def test_default_n_context_docs_accepted(self, client):
        # Omitting n_context_docs should use the config default (3) without 422
        response = client.post("/rag", json={"question": "test"})
        # 200 or a domain error (502/504) — anything but a validation error
        assert response.status_code != 422

    def test_default_temperature_accepted(self, client):
        response = client.post("/rag", json={"question": "test"})
        assert response.status_code != 422
