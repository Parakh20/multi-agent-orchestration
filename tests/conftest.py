"""Shared fakes: a scripted stand-in for google-genai's async client, so the
agent loop, orchestrator and judge run offline without an API key."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types


def text_response(text: str, prompt_tokens: int = 10, output_tokens: int = 5) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        function_calls=None,
        usage_metadata=SimpleNamespace(prompt_token_count=prompt_tokens, candidates_token_count=output_tokens),
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[types.Part.from_text(text=text)]))],
    )


def function_call_response(name: str, args: dict[str, Any], tokens: int = 8) -> SimpleNamespace:
    part = types.Part.from_function_call(name=name, args=args)
    return SimpleNamespace(
        text=None,
        function_calls=[SimpleNamespace(name=name, args=args)],
        usage_metadata=SimpleNamespace(prompt_token_count=tokens, candidates_token_count=0),
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
    )


class FakeGenaiClient:
    """Returns queued responses (or raises queued exceptions) in order."""

    def __init__(self, responses: list[Any]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate_content))

    async def _generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture(autouse=True)
def _no_real_api_keys(monkeypatch):
    """Tests must never reach a real API, even if a developer has keys exported."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
