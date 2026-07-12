"""Single-agent baseline: the same tasks, same model, same tool budget, but
no orchestration, decomposition, or review loop.
"""
from typing import Any

from agents.base_agent import Agent, AgentResult, DEFAULT_MAX_TURNS, DEFAULT_MODEL
from tools.calculator import calculator_tool
from tools.file_tools import write_output_tool
from tools.text_tools import extract_tool, structure_tool, summarise_tool
from tools.web_search import web_search_tool

BASELINE_SYSTEM_PROMPT = (
    "You are a careful, accurate assistant. Research using web search when "
    "needed, verify claims, and produce a clear, well-structured, "
    "well-sourced response to the user's task."
)


class SingleAgentBaseline:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_turns: int = DEFAULT_MAX_TURNS,
        tracer: Any | None = None,
    ) -> None:
        self._agent = Agent(
            name="single_agent_baseline",
            role="generalist",
            system_prompt=BASELINE_SYSTEM_PROMPT,
            tools=[web_search_tool, calculator_tool, summarise_tool, extract_tool, structure_tool, write_output_tool],
            model=model,
            max_turns=max_turns,
            tracer=tracer,
        )

    async def run(self, task: str) -> AgentResult:
        return await self._agent.run(task)


if __name__ == "__main__":
    import asyncio

    async def _smoke_test() -> None:
        baseline = SingleAgentBaseline()
        result = await baseline.run("What is 2 + 2?")
        assert result.success or result.error, "run() must set success or error"
        print(f"success={result.success} error={result.error}")
        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
