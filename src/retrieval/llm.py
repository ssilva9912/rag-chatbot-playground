"""LLM client module supporting Ollama and OpenAI-compatible APIs.
@author: Aarti Dashore, Sebastian Silva Arcos
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid
=190380
@version: 4.0.0+w26
"""

"""LLM client module supporting Ollama and OpenAI-compatible APIs.
@author: Aarti Dashore, Sebastian Silva Arcos
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid
=190380
@version: 4.0.0+w26
"""

import json
import logging
from typing import AsyncIterator, Iterator, Optional

import httpx

from retrieval.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
        api_key: Optional[str] = LLM_API_KEY,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "ollama"
        self.timeout = timeout

    def _build_messages(
        self,
        prompt: str,
        system_prompt: Optional[str],
        conversation_history: Optional[list],
    ) -> list:
        """Assemble the messages array for the chat completions API."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if conversation_history:
            messages.extend(conversation_history)
        messages.append({"role": "user", "content": prompt})
        return messages

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        conversation_history: Optional[list] = None,
    ) -> str:
        """Generate a response from the LLM given a prompt (blocking).

        Args:
            prompt: The user prompt to send.
            system_prompt: Optional system-level instructions.
            temperature: Sampling temperature (0.0 - 1.0).
            max_tokens: Maximum number of tokens in the response.
            conversation_history: Optional list of prior messages.

        Returns:
            The generated text response.

        Raises:
            RuntimeError: If the request fails or the response is malformed.
        """
        messages = self._build_messages(prompt, system_prompt, conversation_history)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        url = f"{self.base_url}/v1/chat/completions"

        try:
            response = httpx.post(
                url,
                json=payload,
                headers=self._headers(),
                timeout=self.timeout,
            )
            response.raise_for_status()
        except httpx.TimeoutException:
            logger.error("LLM request timed out after %.1fs", self.timeout)
            raise RuntimeError(f"Request to LLM timed out after {self.timeout} seconds.")
        except httpx.HTTPStatusError as e:
            logger.error("LLM HTTP error %s: %s", e.response.status_code, e.response.text)
            raise RuntimeError(
                f"LLM request failed with status {e.response.status_code}: {e.response.text}"
            )
        except httpx.RequestError as e:
            logger.error("LLM connection error: %s", e)
            raise RuntimeError(f"LLM request error: {e}")

        try:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            logger.error("Unexpected LLM response format: %s | body: %s", e, response.text)
            raise RuntimeError(f"Unexpected response format from LLM: {e}\n{response.text}")

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        conversation_history: Optional[list] = None,
    ) -> Iterator[str]:
        """Stream tokens from the LLM synchronously (kept for compatibility).

        Yields:
            Text tokens as they are received from the LLM.
        """
        messages = self._build_messages(prompt, system_prompt, conversation_history)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        url = f"{self.base_url}/v1/chat/completions"

        try:
            with httpx.stream(
                "POST", url, json=payload, headers=self._headers(), timeout=self.timeout
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                        except (KeyError, IndexError, json.JSONDecodeError):
                            continue
        except httpx.TimeoutException:
            logger.error("LLM stream timed out after %.1fs", self.timeout)
            raise RuntimeError(f"Stream request to LLM timed out after {self.timeout} seconds.")
        except httpx.HTTPStatusError as e:
            logger.error("LLM stream HTTP error %s: %s", e.response.status_code, e.response.text)
            raise RuntimeError(
                f"LLM stream request failed with status {e.response.status_code}: {e.response.text}"
            )
        except httpx.RequestError as e:
            logger.error("LLM stream connection error: %s", e)
            raise RuntimeError(f"LLM stream request error: {e}")

    async def generate_stream_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        conversation_history: Optional[list] = None,
    ) -> AsyncIterator[str]:
        """Stream tokens using a fully async httpx client — no blocking I/O.

        This is the correct method to call from FastAPI async endpoints so
        uvicorn can flush each token to the browser as soon as it arrives.

        Yields:
            Text tokens as they are received from the LLM.

        Raises:
            RuntimeError: If the request fails or the response is malformed.
        """
        messages = self._build_messages(prompt, system_prompt, conversation_history)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        url = f"{self.base_url}/v1/chat/completions"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST", url, json=payload, headers=self._headers()
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data = line[6:]
                            if data.strip() == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                                delta = chunk["choices"][0]["delta"].get("content", "")
                                if delta:
                                    yield delta
                            except (KeyError, IndexError, json.JSONDecodeError):
                                continue
        except httpx.TimeoutException:
            logger.error("Async LLM stream timed out after %.1fs", self.timeout)
            raise RuntimeError(f"Stream request to LLM timed out after {self.timeout} seconds.")
        except httpx.HTTPStatusError as e:
            logger.error("Async LLM stream HTTP error %s: %s", e.response.status_code, e.response.text)
            raise RuntimeError(
                f"LLM stream request failed with status {e.response.status_code}: {e.response.text}"
            )
        except httpx.RequestError as e:
            logger.error("Async LLM stream connection error: %s", e)
            raise RuntimeError(f"LLM stream request error: {e}")

    def is_available(self) -> bool:
        """Check whether the LLM endpoint is reachable."""
        url = f"{self.base_url}/v1/models"
        try:
            response = httpx.get(url, timeout=self.timeout)
            return response.status_code == 200
        except (httpx.RequestError, httpx.TimeoutException):
            return False