"""Tests for the LLM client module using mocked HTTP requests.
@author: Aarti Dashore, Sebastian Silva Arcos
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid
=190380
@version: 4.0.0+w26
"""

# ── Additions to test_llm.py ─────────────────────────────────────────────────
# Paste these classes below the existing TestIsAvailable class.
# They cover the logging calls added in the enhanced llm.py.

import logging
from unittest.mock import Mock, patch

import httpx
import pytest

from retrieval.llm import LLMClient


class TestErrorLogging:
    """Verify that errors are logged at ERROR level (new behaviour)."""

    def setup_method(self):
        self.client = LLMClient()

    @patch("retrieval.llm.httpx.post")
    def test_timeout_is_logged(self, mock_post, caplog):
        mock_post.side_effect = httpx.TimeoutException("timed out")

        with caplog.at_level(logging.ERROR, logger="retrieval.llm"):
            with pytest.raises(RuntimeError):
                self.client.generate("hello")

        assert any("timed out" in r.message.lower() for r in caplog.records)

    @patch("retrieval.llm.httpx.post")
    def test_http_error_is_logged(self, mock_post, caplog):
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500 error", request=Mock(), response=mock_response
        )
        mock_post.return_value = mock_response

        with caplog.at_level(logging.ERROR, logger="retrieval.llm"):
            with pytest.raises(RuntimeError):
                self.client.generate("hello")

        assert any("500" in r.message for r in caplog.records)

    @patch("retrieval.llm.httpx.post")
    def test_request_error_is_logged(self, mock_post, caplog):
        mock_post.side_effect = httpx.RequestError("connection refused")

        with caplog.at_level(logging.ERROR, logger="retrieval.llm"):
            with pytest.raises(RuntimeError):
                self.client.generate("hello")

        assert any("connection refused" in r.message.lower() for r in caplog.records)

    @patch("retrieval.llm.httpx.post")
    def test_malformed_response_is_logged(self, mock_post, caplog):
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {"unexpected": "format"}
        mock_response.text = '{"unexpected": "format"}'
        mock_post.return_value = mock_response

        with caplog.at_level(logging.ERROR, logger="retrieval.llm"):
            with pytest.raises(RuntimeError):
                self.client.generate("hello")

        assert any("response format" in r.message.lower() for r in caplog.records)


class TestConfigDefaults:
    """LLMClient should pick up base_url / model from config by default."""

    def test_default_base_url_from_config(self):
        from retrieval.config import LLM_BASE_URL

        client = LLMClient()
        assert client.base_url == LLM_BASE_URL.rstrip("/")

    def test_default_model_from_config(self):
        from retrieval.config import LLM_MODEL

        client = LLMClient()
        assert client.model == LLM_MODEL
