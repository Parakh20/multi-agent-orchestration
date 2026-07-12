"""Research agent: searches the web and synthesizes a structured brief."""
from typing import Any

from agents.base_agent import Agent, DEFAULT_MAX_TURNS, DEFAULT_MODEL
from tools.text_tools import summarise_tool
from tools.web_search import web_search_tool

SYSTEM_PROMPT = (
    "You are a precise research agent. Your job is to find accurate, "
    "up-to-date information on a given topic. Always verify claims by "
    "searching multiple angles. Return a structured research brief with: "
    "key facts, sources, conflicting information (if any), and confidence level."
)


class ResearchAgent(Agent):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_turns: int = DEFAULT_MAX_TURNS,
        tracer: Any | None = None,
    ) -> None:
        super().__init__(
            name="research_agent",
            role="research",
            system_prompt=SYSTEM_PROMPT,
            tools=[web_search_tool, summarise_tool],
            model=model,
            max_turns=max_turns,
            tracer=tracer,
        )


if __name__ == "__main__":
    import asyncio

    async def _smoke_test() -> None:
        agent = ResearchAgent()
        assert agent.name == "research_agent"
        assert {t.name for t in agent.tools} == {"web_search", "summarise"}

        result = await agent.run("Research the key facts about LoRA fine-tuning.")
        assert result.success or result.error, "run() must set success or error"
        print(f"success={result.success} error={result.error}")
        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
