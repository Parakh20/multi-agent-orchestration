"""Streamlit UI: submit a task, watch the multi-agent pipeline work live,
inspect the final output, execution stats, raw trace, and (optionally) a
side-by-side single-agent baseline run.
"""
import asyncio
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from agents.orchestrator import OrchestratorAgent, PipelineResult  # noqa: E402
from evaluation.baseline import SingleAgentBaseline  # noqa: E402
from observability.tracer import ExecutionTracer  # noqa: E402
from observability.visualiser import render_execution_graph  # noqa: E402

AGENT_LABELS = {
    "orchestrator": "Orchestrator",
    "research_agent": "Research Agent",
    "writer_agent": "Writer Agent",
    "reviewer_agent": "Reviewer Agent",
    "single_agent_baseline": "Single Agent",
}


class StreamlitTracer:
    """Forwards every trace event to a live-updating markdown placeholder
    while delegating storage/serialization to a real ExecutionTracer."""

    def __init__(self, container: Any, task_id: str | None = None) -> None:
        self._tracer = ExecutionTracer(task_id=task_id, verbose=False)
        self._container = container
        self._lines: list[str] = []

    def log(self, event_type: str, agent: str, **detail: object) -> None:
        self._tracer.log(event_type, agent, **detail)
        line = self._format(event_type, agent, detail)
        if line:
            self._lines.append(line)
            self._container.markdown("\n\n".join(self._lines))

    def log_message(self, message: object) -> None:
        self._tracer.log_message(message)

    def _format(self, event_type: str, agent: str, detail: dict) -> str | None:
        label = AGENT_LABELS.get(agent, agent)
        if event_type == "agent_started":
            phase = detail.get("phase")
            if phase:
                return f"**{label}:** [{phase}...]"
            return f"**{label}:** [starting]"
        if event_type == "tool_called":
            tool = detail.get("tool", "")
            if tool == "web_search":
                query = str(detail.get("input", "")).split("'query':")[-1].strip(" '{}").split("'")[0]
                return f"**{label}:** [searching {query!r}...]"
            return f"**{label}:** [calling `{tool}`...]"
        if event_type == "agent_completed":
            verdict = detail.get("verdict")
            phase = detail.get("phase")
            if verdict and phase:
                return f"**{label}:** [{phase}... {verdict}]"
            if detail.get("error"):
                return f"**{label}:** [error: {str(detail['error'])[:150]}]"
            tokens = detail.get("tokens_used")
            if tokens is not None:
                return f"**{label}:** [done, tokens={tokens}]"
            return None
        if event_type == "pipeline_completed":
            return f"**{label}:** [pipeline complete, tokens={detail.get('total_tokens', '?')}]"
        return None

    def events(self) -> list:
        return self._tracer.events()

    def save(self) -> Path:
        return self._tracer.save()

    @property
    def task_id(self) -> str:
        return self._tracer.task_id


async def _run_pipeline(task: str, tracer: StreamlitTracer) -> PipelineResult:
    orchestrator = OrchestratorAgent(tracer=tracer)
    return await orchestrator.run_pipeline(task)


async def _run_baseline(task: str) -> object:
    baseline = SingleAgentBaseline()
    return await baseline.run(task)


def main() -> None:
    st.set_page_config(page_title="Multi-Agent Orchestration", layout="wide")
    st.title("Multi-Agent Orchestration")
    st.caption("Research -> Write -> Review, coordinated by an orchestrator agent.")

    task = st.text_area("Task", placeholder="Write a technical overview of LoRA fine-tuning...", height=100)
    compare = st.checkbox("Compare with single agent", value=False)
    submitted = st.button("Run pipeline", type="primary", disabled=not task.strip())

    if not submitted:
        return

    st.subheader("Live execution")
    live_placeholder = st.empty()
    tracer = StreamlitTracer(live_placeholder)

    with st.spinner("Running multi-agent pipeline..."):
        if compare:
            pipeline_result, baseline_result = asyncio.run(
                asyncio.gather(_run_pipeline(task, tracer), _run_baseline(task))
            )
        else:
            pipeline_result = asyncio.run(_run_pipeline(task, tracer))
            baseline_result = None

    saved_trace_path = tracer.save()
    try:
        graph_path = render_execution_graph(tracer.events(), tracer.task_id)
    except Exception:
        graph_path = None

    st.subheader("Final output")
    if pipeline_result.error:
        st.error(f"Pipeline failed: {pipeline_result.error}")
    else:
        st.markdown(pipeline_result.final_output or "_(empty output)_")

    st.subheader("Execution stats")
    stat_cols = st.columns(4)
    stat_cols[0].metric("Agents invoked", len(pipeline_result.agent_trace))
    stat_cols[1].metric("Review iterations", pipeline_result.iterations)
    stat_cols[2].metric("Tokens used", pipeline_result.total_tokens_used)
    stat_cols[3].metric("Time (s)", f"{pipeline_result.execution_time_seconds:.1f}")

    if graph_path is not None and graph_path.exists():
        st.image(str(graph_path), caption="Execution graph")

    if compare and baseline_result is not None:
        st.subheader("Single-agent baseline (for comparison)")
        if baseline_result.error:
            st.error(f"Baseline failed: {baseline_result.error}")
        else:
            st.markdown(baseline_result.output or "_(empty output)_")
        st.caption(
            f"Baseline tokens: {baseline_result.tokens_used} | "
            f"tool calls: {len(baseline_result.tools_called)} | "
            f"turns: {baseline_result.turns}"
        )

    with st.expander("Raw trace"):
        for event in tracer.events():
            st.json(
                {
                    "event_type": event.event_type,
                    "agent": event.agent,
                    "detail": event.detail,
                    "timestamp": event.timestamp,
                },
                expanded=False,
            )
        st.caption(f"Saved to {saved_trace_path}")


if __name__ == "__main__":
    main()
