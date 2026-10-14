import json

import pytest

import observability.tracer as tracer_module
import observability.visualiser as visualiser
from memory.message_bus import Draft, MessageBus, ResearchRequest
from memory.shared_context import SharedContext
from observability.tracer import ExecutionTracer


@pytest.mark.asyncio
async def test_shared_context_keeps_latest_value_and_full_history():
    ctx = SharedContext()
    await ctx.write("draft:v1", "first")
    await ctx.write("draft:v1", "second")
    await ctx.write("research:0", "brief")

    assert await ctx.read("draft:v1") == "second"
    assert await ctx.read("missing") is None
    assert await ctx.read_prefixed("research:") == {"research:0": "brief"}
    assert [e.value for e in await ctx.history("draft:v1")] == ["first", "second"]
    assert len(json.loads(ctx.serialize())) == 3


@pytest.mark.asyncio
async def test_message_bus_delivers_per_recipient_and_traces():
    tracer = ExecutionTracer(task_id="bus_test", verbose=False)
    bus = MessageBus(tracer=tracer)

    await bus.send(ResearchRequest(sender="orchestrator", recipient="research_agent", query="q"))
    await bus.send(Draft(sender="writer_agent", recipient="reviewer_agent", content="d"))

    received = await bus.receive("research_agent")
    assert isinstance(received, ResearchRequest) and received.query == "q"
    assert [e.detail["message_type"] for e in tracer.events()] == ["ResearchRequest", "Draft"]


def test_tracer_rejects_unknown_event_types():
    with pytest.raises(ValueError):
        ExecutionTracer(verbose=False).log("not_an_event", "agent")


def test_tracer_saves_json_and_visualiser_renders_png(monkeypatch, tmp_path):
    monkeypatch.setattr(tracer_module, "TRACE_DIR", tmp_path)
    monkeypatch.setattr(visualiser, "TRACE_DIR", tmp_path)
    tracer = ExecutionTracer(task_id="t1", verbose=False)
    tracer.log("agent_started", "orchestrator", task="demo")
    tracer.log("message_sent", "orchestrator", recipient="research_agent", message_type="ResearchRequest")
    tracer.log("agent_completed", "research_agent", tokens_used=900, duration_seconds=1.8)

    trace_path = tracer.save()
    graph_path = visualiser.render_execution_graph(tracer.events(), tracer.task_id)

    assert [e["event_type"] for e in json.loads(trace_path.read_text())] == [
        "agent_started", "message_sent", "agent_completed",
    ]
    assert graph_path == tmp_path / "t1_graph.png"
    assert graph_path.read_bytes()[:4] == b"\x89PNG"
