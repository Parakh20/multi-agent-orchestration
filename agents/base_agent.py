"""Base agent: a Gemini-driven agentic loop (call -> function_call ->
function_response -> call ...) that specialized agents (research/writer/
reviewer) subclass by fixing their name, role, system_prompt, and tool list.
"""
import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from memory.shared_context import SharedContext
from tools import Tool

load_dotenv()

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-pro")
DEFAULT_MAX_TURNS = 10
DEFAULT_MAX_OUTPUT_TOKENS = 4096
RATE_LIMIT_MAX_RETRIES = 6
RATE_LIMIT_BASE_DELAY_SECONDS = 8.0


async def _generate_with_retry(client: genai.Client, **kwargs: Any) -> Any:
    """Calls generate_content, retrying with exponential backoff on 429s.

    Free-tier Gemini keys cap at a few requests/minute; a multi-agent
    pipeline can easily fire several calls within one minute, so this
    absorbs that instead of failing the whole task on the first 429.
    """
    last_exc: errors.ClientError | None = None
    for attempt in range(RATE_LIMIT_MAX_RETRIES):
        try:
            return await client.aio.models.generate_content(**kwargs)
        except errors.ClientError as exc:
            if getattr(exc, "code", None) != 429:
                raise
            last_exc = exc
            delay = RATE_LIMIT_BASE_DELAY_SECONDS * (2**attempt)
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    input: dict[str, Any]
    output: str


@dataclass
class AgentResult:
    agent_name: str
    task: str
    output: str
    tools_called: list[ToolCallRecord] = field(default_factory=list)
    turns: int = 0
    tokens_used: int = 0
    success: bool = True
    error: str | None = None


def _tools_to_gemini(tools: list[Tool]) -> list[types.Tool]:
    if not tools:
        return []
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=tool.input_schema,
        )
        for tool in tools
    ]
    return [types.Tool(function_declarations=declarations)]


class Agent:
    """Subclass and call super().__init__(...) to fix name/role/prompt/tools."""

    def __init__(
        self,
        name: str,
        role: str,
        system_prompt: str,
        tools: list[Tool] | None = None,
        model: str = DEFAULT_MODEL,
        max_turns: int = DEFAULT_MAX_TURNS,
        tracer: Any | None = None,
    ) -> None:
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.model = model
        self.max_turns = max_turns
        self.tracer = tracer

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self._client = genai.Client(api_key=api_key) if api_key else None

    def _trace(self, event_type: str, **detail: Any) -> None:
        if self.tracer is not None:
            self.tracer.log(event_type, self.name, **detail)

    async def execute_tool(self, function_call: Any) -> str:
        tool_name = function_call.name
        tool_input = dict(function_call.args or {})
        tool = next((t for t in self.tools if t.name == tool_name), None)
        if tool is None:
            return f"Error: unknown tool {tool_name!r}"

        self._trace("tool_called", tool=tool_name, input=str(tool_input))
        try:
            result = await tool.execute(**tool_input)
        except Exception as exc:  # tool failures must not crash the agent loop
            result = f"Error: tool {tool_name!r} raised {exc.__class__.__name__}: {exc}"
        self._trace("tool_returned", tool=tool_name, result_length=len(result))
        return result

    async def run(self, task: str, context: SharedContext | None = None) -> AgentResult:
        if self._client is None:
            return AgentResult(
                agent_name=self.name,
                task=task,
                output="",
                success=False,
                error="GEMINI_API_KEY is not set in the environment.",
            )

        start_time = time.time()
        self._trace("agent_started", task=task[:200])

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=task)])
        ]
        gemini_tools = _tools_to_gemini(self.tools)
        tools_called: list[ToolCallRecord] = []
        total_tokens = 0
        turns = 0

        try:
            while turns < self.max_turns:
                turns += 1
                config = types.GenerateContentConfig(
                    system_instruction=self.system_prompt,
                    max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
                    tools=gemini_tools or None,
                )
                response = await _generate_with_retry(
                    self._client,
                    model=self.model,
                    contents=contents,
                    config=config,
                )

                usage = response.usage_metadata
                if usage is not None:
                    total_tokens += (usage.prompt_token_count or 0) + (usage.candidates_token_count or 0)

                function_calls = response.function_calls or []
                if not function_calls:
                    final_text = response.text or ""
                    self._trace(
                        "agent_completed",
                        tokens_used=total_tokens,
                        duration_seconds=time.time() - start_time,
                    )
                    return AgentResult(
                        agent_name=self.name,
                        task=task,
                        output=final_text,
                        tools_called=tools_called,
                        turns=turns,
                        tokens_used=total_tokens,
                        success=True,
                    )

                contents.append(response.candidates[0].content)

                response_parts = []
                for function_call in function_calls:
                    output = await self.execute_tool(function_call)
                    tools_called.append(
                        ToolCallRecord(name=function_call.name, input=dict(function_call.args or {}), output=output)
                    )
                    response_parts.append(
                        types.Part.from_function_response(
                            name=function_call.name,
                            response={"result": output},
                        )
                    )
                contents.append(types.Content(role="tool", parts=response_parts))

            self._trace(
                "agent_completed",
                tokens_used=total_tokens,
                duration_seconds=time.time() - start_time,
                hit_max_turns=True,
            )
            return AgentResult(
                agent_name=self.name,
                task=task,
                output="",
                tools_called=tools_called,
                turns=turns,
                tokens_used=total_tokens,
                success=False,
                error=f"Exceeded max_turns ({self.max_turns}) without a final answer.",
            )
        except Exception as exc:
            self._trace("agent_completed", error=str(exc))
            return AgentResult(
                agent_name=self.name,
                task=task,
                output="",
                tools_called=tools_called,
                turns=turns,
                tokens_used=total_tokens,
                success=False,
                error=f"{exc.__class__.__name__}: {exc}",
            )


if __name__ == "__main__":
    import asyncio
    from types import SimpleNamespace

    from tools.calculator import calculator_tool

    async def _smoke_test() -> None:
        # 1. execute_tool dispatch works without needing an API key.
        agent = Agent(name="smoke_agent", role="tester", system_prompt="test", tools=[calculator_tool])
        fake_call = SimpleNamespace(name="calculator", args={"expression": "2 + 2"})
        result = await agent.execute_tool(fake_call)
        assert result == "4", result

        # 2. unknown tool is handled gracefully, not raised.
        fake_call_bad = SimpleNamespace(name="nonexistent_tool", args={})
        result_bad = await agent.execute_tool(fake_call_bad)
        assert result_bad.startswith("Error:"), result_bad

        # 3. run() never raises: either it succeeds, or it returns a populated
        # error (missing key, quota, network, etc). Both are environment-
        # dependent, so we only assert the contract, not which branch fires.
        run_result = await agent.run("What is 2+2?")
        assert run_result.success or run_result.error, "run() must set success or error"
        print(f"success={run_result.success} error={run_result.error}")

        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
