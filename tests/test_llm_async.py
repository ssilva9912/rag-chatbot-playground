"""Tests for LLMClient.generate_stream_async — async streaming via httpx.AsyncClient.
@author: Sebastian Silva & Aarti Dashore
Seattle University, ARIN 5360
@version: 4.0.0+w26
"""

import json
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest

from retrieval.llm import LLMClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_async_stream_response(tokens: list[str]):
    """Build a mock async streaming response from a list of token strings."""
    lines = []
    for token in tokens:
        chunk = {"choices": [{"delta": {"content": token}}]}
        lines.append(f"data: {json.dumps(chunk)}")
    lines.append("data: [DONE]")

    mock_response = MagicMock()
    mock_response.raise_for_status = Mock()

    async def aiter_lines():
        for line in lines:
            yield line

    mock_response.aiter_lines = aiter_lines

    # async context manager support
    mock_response.__aenter__ = AsyncMock(return_value=mock_response)
    mock_response.__aexit__ = AsyncMock(return_value=False)
    return mock_response


def _make_async_client(stream_response):
    """Wrap a stream response in a mock AsyncClient context manager."""
    mock_client = MagicMock()
    mock_client.stream = MagicMock(return_value=stream_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    return mock_client


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGenerateStreamAsync:
    """generate_stream_async yields tokens via fully async httpx."""

    def setup_method(self):
        self.client = LLMClient()

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_yields_tokens(self, mock_async_client_cls):
        resp = _make_async_stream_response(["Hello", " world", "!"])
        mock_async_client_cls.return_value = _make_async_client(resp)

        tokens = []
        async for token in self.client.generate_stream_async("hi"):
            tokens.append(token)

        assert tokens == ["Hello", " world", "!"]

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_includes_system_prompt_in_messages(self, mock_async_client_cls):
        resp = _make_async_stream_response(["ok"])
        mock_client = _make_async_client(resp)
        mock_async_client_cls.return_value = mock_client

        tokens = []
        async for token in self.client.generate_stream_async("hi", system_prompt="Be brief."):
            tokens.append(token)

        call_kwargs = mock_client.stream.call_args
        messages = call_kwargs[1]["json"]["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "Be brief."

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_includes_conversation_history(self, mock_async_client_cls):
        resp = _make_async_stream_response(["Sure"])
        mock_client = _make_async_client(resp)
        mock_async_client_cls.return_value = mock_client

        history = [
            {"role": "user", "content": "prev question"},
            {"role": "assistant", "content": "prev answer"},
        ]
        tokens = []
        async for token in self.client.generate_stream_async(
            "follow up", conversation_history=history
        ):
            tokens.append(token)

        call_kwargs = mock_client.stream.call_args
        messages = call_kwargs[1]["json"]["messages"]
        roles = [m["role"] for m in messages]
        assert "assistant" in roles

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_stream_flag_set_in_payload(self, mock_async_client_cls):
        resp = _make_async_stream_response(["hi"])
        mock_client = _make_async_client(resp)
        mock_async_client_cls.return_value = mock_client

        async for _ in self.client.generate_stream_async("hello"):
            pass

        call_kwargs = mock_client.stream.call_args
        assert call_kwargs[1]["json"]["stream"] is True

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_skips_malformed_chunks(self, mock_async_client_cls):
        lines = [
            "data: not valid json",
            'data: {"choices": [{"delta": {"content": "ok"}}]}',
            "data: [DONE]",
        ]
        mock_response = MagicMock()
        mock_response.raise_for_status = Mock()

        async def aiter_lines():
            for line in lines:
                yield line

        mock_response.aiter_lines = aiter_lines
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_client = _make_async_client(mock_response)
        mock_async_client_cls.return_value = mock_client

        tokens = []
        async for token in self.client.generate_stream_async("hi"):
            tokens.append(token)

        assert tokens == ["ok"]

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_timeout_raises_runtime_error(self, mock_async_client_cls):
        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream.side_effect = httpx.TimeoutException("timed out")
        mock_async_client_cls.return_value = mock_client

        with pytest.raises(RuntimeError, match="timed out"):
            async for _ in self.client.generate_stream_async("hi"):
                pass

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_http_error_raises_runtime_error(self, mock_async_client_cls):
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500", request=Mock(), response=Mock(status_code=500, text="error")
        )
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream = MagicMock(return_value=mock_response)
        mock_async_client_cls.return_value = mock_client

        with pytest.raises(RuntimeError, match="500"):
            async for _ in self.client.generate_stream_async("hi"):
                pass

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_request_error_raises_runtime_error(self, mock_async_client_cls):
        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream.side_effect = httpx.RequestError("connection refused")
        mock_async_client_cls.return_value = mock_client

        with pytest.raises(RuntimeError, match="connection refused"):
            async for _ in self.client.generate_stream_async("hi"):
                pass

    @pytest.mark.asyncio
    @patch("retrieval.llm.httpx.AsyncClient")
    async def test_stops_at_done_sentinel(self, mock_async_client_cls):
        """Tokens after [DONE] should not be yielded."""
        lines = [
            'data: {"choices": [{"delta": {"content": "first"}}]}',
            "data: [DONE]",
            'data: {"choices": [{"delta": {"content": "should_not_appear"}}]}',
        ]
        mock_response = MagicMock()
        mock_response.raise_for_status = Mock()

        async def aiter_lines():
            for line in lines:
                yield line

        mock_response.aiter_lines = aiter_lines
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_client = _make_async_client(mock_response)
        mock_async_client_cls.return_value = mock_client

        tokens = []
        async for token in self.client.generate_stream_async("hi"):
            tokens.append(token)

        assert tokens == ["first"]
        assert "should_not_appear" not in tokens
