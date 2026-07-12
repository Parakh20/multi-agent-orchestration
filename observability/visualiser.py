"""Render a pipeline's execution graph (agents + message edges) to PNG."""
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless rendering, no display needed
import matplotlib.pyplot as plt
import networkx as nx

from observability.tracer import TRACE_DIR, TraceEvent

NODE_COLOR = "#4C72B0"
EDGE_COLOR = "#888888"
FIGURE_SIZE = (10, 7)


def _agent_label(agent: str, completed_details: dict[str, Any]) -> str:
    detail = completed_details.get(agent, {})
    tokens = detail.get("tokens_used")
    duration = detail.get("duration_seconds")
    label = agent
    if tokens is not None:
        label += f"\ntokens={tokens}"
    if duration is not None:
        label += f"\ntime={duration:.1f}s"
    return label


def render_execution_graph(events: list[TraceEvent], task_id: str) -> Path:
    graph = nx.DiGraph()
    completed_details: dict[str, dict[str, Any]] = {}

    for event in events:
        if event.event_type in ("agent_started", "agent_completed"):
            graph.add_node(event.agent)
        if event.event_type == "agent_completed":
            completed_details[event.agent] = event.detail
        if event.event_type == "message_sent":
            recipient = event.detail.get("recipient", "unknown")
            graph.add_node(event.agent)
            graph.add_node(recipient)
            graph.add_edge(event.agent, recipient, label=event.detail.get("message_type", ""))

    if graph.number_of_nodes() == 0:
        graph.add_node("orchestrator")

    labels = {node: _agent_label(node, completed_details) for node in graph.nodes}
    edge_labels = nx.get_edge_attributes(graph, "label")

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    pos = nx.spring_layout(graph, seed=42)
    nx.draw_networkx_nodes(graph, pos, node_color=NODE_COLOR, node_size=2200, ax=ax)
    nx.draw_networkx_edges(graph, pos, edge_color=EDGE_COLOR, arrows=True, ax=ax)
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8, font_color="white", ax=ax)
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=7, ax=ax)
    ax.set_title(f"Execution graph: {task_id}")
    ax.axis("off")

    out_path = TRACE_DIR / f"{task_id}_graph.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    from observability.tracer import ExecutionTracer

    tracer = ExecutionTracer(task_id="smoke_test_graph", verbose=False)
    tracer.log("agent_started", "orchestrator", task="demo")
    tracer.log("message_sent", "orchestrator", recipient="research_agent", message_type="ResearchRequest")
    tracer.log("agent_completed", "research_agent", tokens_used=900, duration_seconds=1.8)
    tracer.log("message_sent", "research_agent", recipient="writer_agent", message_type="WritingRequest")
    tracer.log("agent_completed", "writer_agent", tokens_used=1500, duration_seconds=3.1)

    path = render_execution_graph(tracer.events(), tracer.task_id)
    assert path.exists()
    print(f"Saved graph to {path}")
    print("SMOKE TEST PASSED")
