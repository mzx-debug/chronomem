"""Minimal chat-model adapter.

Deliberately dependency-free: one POST to an OpenAI-compatible
``/chat/completions`` endpoint with the standard library. Works unchanged
against OpenAI, DeepSeek, Qwen, Moonshot, vLLM, LM Studio or Ollama, which
matters because the judge is the only component that needs a model and nobody
should have to install an SDK to try the project.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol


class LLMError(Exception):
    """Transport or protocol failure talking to the model."""


class ChatModel(Protocol):
    def complete(self, *, system: str, user: str, json_mode: bool | None = None) -> str:
        ...


class OpenAICompatibleChat:
    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
        json_mode: bool = True,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.getenv("CHRONOMEM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.temperature = temperature
        self.timeout = timeout
        self.json_mode = json_mode
        # Token accounting, so cost per memory write is measurable rather than guessed.
        self.last_usage: dict[str, int] | None = None

    def complete(self, *, system: str, user: str, json_mode: bool | None = None) -> str:
        """One completion. ``json_mode`` overrides the instance default per call.

        The default is JSON because both built-in callers (extractor, judge) are
        JSON producers. Anything that reads text back — answering a question, for
        instance — must opt out: providers like DeepSeek reject a JSON-mode
        request whose prompt never mentions JSON.
        """
        if not self.api_key:
            raise LLMError(
                "no API key: set CHRONOMEM_API_KEY or OPENAI_API_KEY, or pass api_key="
            )

        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        if self.json_mode if json_mode is None else json_mode:
            payload["response_format"] = {"type": "json_object"}

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise LLMError(f"HTTP {exc.code} from {self.base_url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMError(f"request to {self.base_url} failed: {exc}") from exc

        try:
            self.last_usage = body.get("usage")
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {str(body)[:400]}") from exc
