"""Orchestrator: decomposes a task, fans research out in parallel, drives a
write -> review -> revise loop (bounded), and returns the final output plus
a full execution trace.
"""
import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from agents.base_agent import AgentResult, DEFAULT_MODEL, _generate_with_retry
from agents.research_agent import ResearchAgent
from agents.reviewer_agent import ReviewerAgent
from agents.writer_agent import WriterAgent
from memory.message_bus import MessageBus, ResearchResult
from memory.shared_context import SharedContext

load_dotenv()

MAX_REVIEW_ITERATIONS = 3
DECOMPOSE_MAX_TOKENS = 1024

ORCHESTRATOR_SYSTEM_PROMPT = (
    "You are a task orchestrator. You receive a complex task and decompose "
    "it into subtasks for specialized agents. You delegate, collect results, "
    "and decide when the final output is ready. You do not do research or "
    "writing yourself - you coordinate the agents that do."
)

DECOMPOSE_TOOL_NAME = "decompose_task"
DECOMPOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "research_queries": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific, searchable questions or topics to research.",
        },
        "writing_task": {
            "type": "string",
            "description": "What the writer agent should produce, in plain language.",
        },
        "success_criteria": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Concrete criteria the final output must satisfy.",
        },
    },
    "required": ["research_queries", "writing_task", "success_criteria"],
}


@dataclass(frozen=True)
class Decomposition:
    research_queries: list[str]
    writing_task: str
    success_criteria: list[str]


@dataclass
class PipelineResult:
    task: str
    final_output: str
    iterations: int = 0
    research_queries_run: int = 0
    total_tokens_used: int = 0
    total_tool_calls: int = 0
    execution_time_seconds: float = 0.0
    agent_trace: list[AgentResult] = field(default_factory=list)
    error: str | None = None


class OrchestratorAgent:
    def __init__(self, model: str = DEFAULT_MODEL, tracer: Any | None = None) -> None:
        self.model = model
        self.tracer = tracer
        self.context = SharedContext()
        self.bus = MessageBus(tracer=tracer)

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self._client = genai.Client(api_key=api_key) if api_key else None

    def _trace(self, event_type: str, **detail: Any) -> None:
        if self.tracer is not None:
            self.tracer.log(event_type, "orchestrator", **detail)

    async def decompose(self, task: str) -> Decomposition:
        if self._client is None:
            raise RuntimeError("GEMINI_API_KEY is not set in the environment.")

        decompose_tool = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=DECOMPOSE_TOOL_NAME,
                    description=(
                        "Decompose a complex task into specific research queries, a "
                        "writing task for the writer agent, and success criteria for "
                        "the reviewer."
                    ),
                    parameters_json_schema=DECOMPOSE_SCHEMA,
                )
            ]
        )
        response = await _generate_with_retry(
            self._client,
            model=self.model,
            contents=f"Decompose this task: {task}",
            config=types.GenerateContentConfig(
                system_instruction=ORCHESTRATOR_SYSTEM_PROMPT,
                max_output_tokens=DECOMPOSE_MAX_TOKENS,
                tools=[decompose_tool],
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY", allowed_function_names=[DECOMPOSE_TOOL_NAME]
                    )
                ),
            ),
        )
        function_calls = response.function_calls or []
        if not function_calls:
            raise RuntimeError("Decompose call returned no function call.")
        data = dict(function_calls[0].args or {})
        return Decomposition(
            research_queries=list(data.get("research_queries", [])),
            writing_task=data.get("writing_task", task),
            success_criteria=list(data.get("success_criteria", [])),
        )

    async def run_pipeline(self, task: str) -> PipelineResult:
        start_time = time.time()
        self._trace("agent_started", task=task[:200])
        agent_trace: list[AgentResult] = []
        total_tokens = 0
        total_tool_calls = 0

        try:
            decomposition = await self.decompose(task)
        except Exception as exc:
            error = f"{exc.__class__.__name__}: {exc}"
            self._trace("agent_completed", error=error)
            return PipelineResult(
                task=task,
                final_output="",
                execution_time_seconds=time.time() - start_time,
                error=error,
            )
        await self.context.write("decomposition", decomposition.__dict__)

        research_results = await asyncio.gather(
            *[
                ResearchAgent(model=self.model, tracer=self.tracer).run(query)
                for query in decomposition.research_queries
            ]
        )
        for i, research_result in enumerate(research_results):
            agent_trace.append(research_result)
            total_tokens += research_result.tokens_used
            total_tool_calls += len(research_result.tools_called)
            await self.context.write(f"research:{i}", research_result.output)
            await self.bus.send(
                ResearchResult(
                    sender="research_agent",
                    recipient="orchestrator",
                    query=decomposition.research_queries[i],
                    brief=research_result.output,
                )
            )

        writer = WriterAgent(model=self.model, tracer=self.tracer)
        briefs = [r.output for r in research_results]
        if self.tracer is not None:
            self.tracer.log("agent_started", "writer_agent", phase="drafting")
        draft_result = await writer.run(self._build_writing_prompt(decomposition.writing_task, briefs))
        agent_trace.append(draft_result)
        total_tokens += draft_result.tokens_used
        total_tool_calls += len(draft_result.tools_called)
        await self.context.write("draft:v1", draft_result.output)
        current_draft = draft_result.output

        reviewer = ReviewerAgent(model=self.model, tracer=self.tracer)
        iterations = 0
        for iteration in range(1, MAX_REVIEW_ITERATIONS + 1):
            iterations = iteration
            if self.tracer is not None:
                self.tracer.log("agent_started", "reviewer_agent", phase=f"reviewing v{iteration}")
            review_result = await reviewer.run(self._build_review_prompt(decomposition.writing_task, current_draft))
            agent_trace.append(review_result)
            total_tokens += review_result.tokens_used
            total_tool_calls += len(review_result.tools_called)
            await self.context.write(f"review:v{iteration}", review_result.output)

            approved = review_result.success and self._is_approved(review_result.output)
            if self.tracer is not None:
                self.tracer.log(
                    "agent_completed",
                    "reviewer_agent",
                    phase=f"reviewing v{iteration}",
                    verdict="APPROVED" if approved else "REVISION_NEEDED",
                )
            if not review_result.success or approved:
                break

            extra_research = ""
            if "fact" in review_result.output.lower() or "source" in review_result.output.lower():
                gap_result = await ResearchAgent(model=self.model, tracer=self.tracer).run(
                    f"Original task: {decomposition.writing_task}\n"
                    f"Reviewer feedback: {review_result.output}\n"
                    "Research any facts needed to address this feedback."
                )
                agent_trace.append(gap_result)
                total_tokens += gap_result.tokens_used
                total_tool_calls += len(gap_result.tools_called)
                extra_research = gap_result.output
                await self.context.write(f"research:gap:{iteration}", extra_research)

            if self.tracer is not None:
                self.tracer.log("agent_started", "writer_agent", phase="revising", iteration=iteration)
            revised = await writer.run(self._build_revision_prompt(current_draft, review_result.output, extra_research))
            agent_trace.append(revised)
            total_tokens += revised.tokens_used
            total_tool_calls += len(revised.tools_called)
            current_draft = revised.output
            await self.context.write(f"draft:v{iteration + 1}", current_draft)

        self._trace("pipeline_completed", total_tokens=total_tokens, iterations=iterations)
        return PipelineResult(
            task=task,
            final_output=current_draft,
            iterations=iterations,
            research_queries_run=len(decomposition.research_queries),
            total_tokens_used=total_tokens,
            total_tool_calls=total_tool_calls,
            execution_time_seconds=time.time() - start_time,
            agent_trace=agent_trace,
        )

    @staticmethod
    def _is_approved(review_text: str) -> bool:
        upper = review_text.upper()
        approved_idx = upper.find("APPROVED")
        revision_idx = upper.find("REVISION_NEEDED")
        if approved_idx == -1:
            return False
        return revision_idx == -1 or approved_idx < revision_idx

    @staticmethod
    def _build_writing_prompt(writing_task: str, briefs: list[str]) -> str:
        joined = "\n\n".join(f"Research brief {i + 1}:\n{b}" for i, b in enumerate(briefs))
        return f"Writing task: {writing_task}\n\n{joined}\n\nWrite the content now."

    @staticmethod
    def _build_review_prompt(writing_task: str, draft: str) -> str:
        return f"Original task: {writing_task}\n\nDraft to review:\n{draft}"

    @staticmethod
    def _build_revision_prompt(draft: str, feedback: str, extra_research: str) -> str:
        extra = f"\n\nAdditional research:\n{extra_research}" if extra_research else ""
        return f"Revise this draft based on the feedback.\n\nDraft:\n{draft}\n\nFeedback:\n{feedback}{extra}"


if __name__ == "__main__":
    import asyncio

    from observability.tracer import ExecutionTracer

    async def _smoke_test() -> None:
        tracer = ExecutionTracer(task_id="smoke_test_orchestrator")
        orchestrator = OrchestratorAgent(tracer=tracer)

        result = await orchestrator.run_pipeline("Write a short technical overview of LoRA fine-tuning.")
        # decompose() needs a live, funded API key; without one this must
        # degrade gracefully (error set, no exception) rather than crash.
        assert result.final_output or result.error, "pipeline must set output or error"
        print(f"iterations={result.iterations} tokens={result.total_tokens_used} error={result.error}")

        tracer.save()
        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
