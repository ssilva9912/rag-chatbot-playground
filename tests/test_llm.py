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
from unittest.mock import MagicMock, Mock, patch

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


class TestGenerateStream:
    """Verify generate_stream yields tokens and handles errors correctly."""

    def setup_method(self):
        self.client = LLMClient()

    def _make_stream_response(self, tokens):
        """Build a mock streaming response from a list of token strings."""
        lines = []
        for token in tokens:
            import json

            chunk = {"choices": [{"delta": {"content": token}}]}
            lines.append(f"data: {json.dumps(chunk)}")
        lines.append("data: [DONE]")

        mock_response = MagicMock()
        mock_response.raise_for_status = Mock()
        mock_response.iter_lines.return_value = iter(lines)
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = Mock(return_value=False)
        return mock_response

    @patch("retrieval.llm.httpx.stream")
    def test_stream_yields_tokens(self, mock_stream):
        mock_stream.return_value = self._make_stream_response(["Hello", " world", "!"])

        tokens = list(self.client.generate_stream("hi"))

        assert tokens == ["Hello", " world", "!"]

    @patch("retrieval.llm.httpx.stream")
    def test_stream_with_system_prompt(self, mock_stream):
        mock_stream.return_value = self._make_stream_response(["Hi"])

        tokens = list(self.client.generate_stream("hi", system_prompt="You are helpful."))

        assert tokens == ["Hi"]
        call_kwargs = mock_stream.call_args
        messages = call_kwargs[1]["json"]["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are helpful."

    @patch("retrieval.llm.httpx.stream")
    def test_stream_with_conversation_history(self, mock_stream):
        mock_stream.return_value = self._make_stream_response(["Sure"])

        history = [
            {"role": "user", "content": "previous question"},
            {"role": "assistant", "content": "previous answer"},
        ]
        tokens = list(self.client.generate_stream("follow up", conversation_history=history))

        assert tokens == ["Sure"]
        call_kwargs = mock_stream.call_args
        messages = call_kwargs[1]["json"]["messages"]
        roles = [m["role"] for m in messages]
        assert "user" in roles
        assert "assistant" in roles

    @patch("retrieval.llm.httpx.stream")
    def test_stream_timeout_raises_runtime_error(self, mock_stream):
        mock_stream.side_effect = httpx.TimeoutException("timed out")

        with pytest.raises(RuntimeError, match="timed out"):
            list(self.client.generate_stream("hi"))

    @patch("retrieval.llm.httpx.stream")
    def test_stream_http_error_raises_runtime_error(self, mock_stream):
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500", request=Mock(), response=Mock(status_code=500, text="error")
        )
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = Mock(return_value=False)
        mock_stream.return_value = mock_response

        with pytest.raises(RuntimeError, match="500"):
            list(self.client.generate_stream("hi"))

    @patch("retrieval.llm.httpx.stream")
    def test_stream_skips_malformed_chunks(self, mock_stream):
        """Malformed JSON lines should be silently skipped."""
        lines = [
            "data: not valid json",
            'data: {"choices": [{"delta": {"content": "ok"}}]}',
            "data: [DONE]",
        ]
        mock_response = MagicMock()
        mock_response.raise_for_status = Mock()
        mock_response.iter_lines.return_value = iter(lines)
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = Mock(return_value=False)
        mock_stream.return_value = mock_response

        tokens = list(self.client.generate_stream("hi"))
        assert tokens == ["ok"]

    @patch("retrieval.llm.httpx.stream")
    def test_stream_sets_stream_true_in_payload(self, mock_stream):
        mock_stream.return_value = self._make_stream_response(["hi"])

        list(self.client.generate_stream("hello"))

        call_kwargs = mock_stream.call_args
        assert call_kwargs[1]["json"]["stream"] is True
