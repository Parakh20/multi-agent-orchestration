"""Tool abstraction shared by all agent tools.

Each tool exposes a JSON Schema (passed directly as a Gemini
FunctionDeclaration's parameters_json_schema) plus an async callable, so
agents can list tools for the API and dispatch calls by name.
"""
from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    func: Callable[..., Awaitable[str]]

    async def execute(self, **kwargs: Any) -> str:
        return await self.func(**kwargs)
