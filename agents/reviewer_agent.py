"""Reviewer agent: fact-checks and grades a draft as APPROVED or REVISION_NEEDED."""
from typing import Any

from agents.base_agent import Agent, DEFAULT_MAX_TURNS, DEFAULT_MODEL
from tools.text_tools import extract_tool
from tools.web_search import web_search_tool

SYSTEM_PROMPT = (
    "You are a rigorous reviewer. Your job is to:\n"
    "1. Fact-check: does every claim have source support?\n"
    "2. Completeness: does the output address the original task?\n"
    "3. Quality: is it clear, accurate, and well-structured?\n"
    "Return: APPROVED (with notes) or REVISION_NEEDED (with specific, "
    "actionable feedback)."
)


class ReviewerAgent(Agent):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_turns: int = DEFAULT_MAX_TURNS,
        tracer: Any | None = None,
    ) -> None:
        super().__init__(
            name="reviewer_agent",
            role="review",
            system_prompt=SYSTEM_PROMPT,
            tools=[web_search_tool, extract_tool],
            model=model,
            max_turns=max_turns,
            tracer=tracer,
        )


if __name__ == "__main__":
    import asyncio

    async def _smoke_test() -> None:
        agent = ReviewerAgent()
        assert agent.name == "reviewer_agent"
        assert {t.name for t in agent.tools} == {"web_search", "extract"}

        result = await agent.run(
            "Original task: summarise LoRA in two sentences. "
            "Draft: 'LoRA is a fine-tuning method that adds adapters.' "
            "Review this draft."
        )
        assert result.success or result.error, "run() must set success or error"
        print(f"success={result.success} error={result.error}")
        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
