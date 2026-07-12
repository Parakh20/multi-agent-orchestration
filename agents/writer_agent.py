"""Writer agent: turns research briefs into structured written content."""
from typing import Any

from agents.base_agent import Agent, DEFAULT_MAX_TURNS, DEFAULT_MODEL
from tools.file_tools import write_output_tool
from tools.text_tools import structure_tool

SYSTEM_PROMPT = (
    "You are a technical writer. You receive a research brief and a writing "
    "task. Produce clear, well-structured content that accurately reflects "
    "the research. Always cite sources from the brief. Ask clarifying "
    "questions if the brief is insufficient before writing."
)


class WriterAgent(Agent):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_turns: int = DEFAULT_MAX_TURNS,
        tracer: Any | None = None,
    ) -> None:
        super().__init__(
            name="writer_agent",
            role="writing",
            system_prompt=SYSTEM_PROMPT,
            tools=[structure_tool, write_output_tool],
            model=model,
            max_turns=max_turns,
            tracer=tracer,
        )


if __name__ == "__main__":
    import asyncio

    async def _smoke_test() -> None:
        agent = WriterAgent()
        assert agent.name == "writer_agent"
        assert {t.name for t in agent.tools} == {"structure", "write_output"}

        result = await agent.run(
            "Research brief: LoRA freezes base weights and injects low-rank "
            "adapters, cutting trainable parameters. Writing task: write a "
            "two-sentence summary for a technical audience."
        )
        assert result.success or result.error, "run() must set success or error"
        print(f"success={result.success} error={result.error}")
        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
