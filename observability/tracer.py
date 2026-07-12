"""Execution tracing: logs every agent/tool/message event, prints a live
color-coded view to the terminal, and persists the full trace to JSON.
"""
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TRACE_DIR = Path(__file__).resolve().parent.parent / "results" / "traces"
TRACE_DIR.mkdir(parents=True, exist_ok=True)

_COLORS = {
    "orchestrator": "\033[95m",
    "research_agent": "\033[94m",
    "writer_agent": "\033[92m",
    "reviewer_agent": "\033[93m",
}
_RESET = "\033[0m"
_DEFAULT_COLOR = "\033[97m"
_MAX_DETAIL_VALUE_LENGTH = 120

EVENT_TYPES = {
    "agent_started",
    "tool_called",
    "tool_returned",
    "message_sent",
    "agent_completed",
    "pipeline_completed",
}


@dataclass(frozen=True)
class TraceEvent:
    event_type: str
    agent: str
    detail: dict[str, Any]
    timestamp: float = field(default_factory=time.time)


class ExecutionTracer:
    def __init__(self, task_id: str | None = None, verbose: bool = True) -> None:
        self.task_id = task_id or uuid.uuid4().hex[:12]
        self.verbose = verbose
        self._events: list[TraceEvent] = []

    def log(self, event_type: str, agent: str, **detail: Any) -> None:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Unknown event_type: {event_type!r}")
        event = TraceEvent(event_type=event_type, agent=agent, detail=detail)
        self._events.append(event)
        if self.verbose:
            self._print(event)

    def log_message(self, message: Any) -> None:
        """Duck-typed sink matching memory.message_bus.MessageTracer."""
        self.log(
            "message_sent",
            message.sender,
            recipient=message.recipient,
            message_type=type(message).__name__,
        )

    def _print(self, event: TraceEvent) -> None:
        color = _COLORS.get(event.agent, _DEFAULT_COLOR)
        parts = []
        for key, value in event.detail.items():
            text = str(value)
            if len(text) > _MAX_DETAIL_VALUE_LENGTH:
                text = text[:_MAX_DETAIL_VALUE_LENGTH] + "..."
            parts.append(f"{key}={text!r}")
        detail_str = f" :: {', '.join(parts)}" if parts else ""
        print(f"{color}[{event.agent}] {event.event_type}{detail_str}{_RESET}")

    def events(self) -> list[TraceEvent]:
        return list(self._events)

    def save(self) -> Path:
        path = TRACE_DIR / f"{self.task_id}.json"
        path.write_text(
            json.dumps([asdict(e) for e in self._events], indent=2, default=str),
            encoding="utf-8",
        )
        return path


if __name__ == "__main__":
    tracer = ExecutionTracer(task_id="smoke_test")
    tracer.log("agent_started", "research_agent", task="research LoRA")
    tracer.log("tool_called", "research_agent", tool="web_search", query="LoRA fine-tuning")
    tracer.log("tool_returned", "research_agent", tool="web_search", result_length=512)
    tracer.log("agent_completed", "research_agent", tokens_used=1200, duration_seconds=2.3)
    tracer.log("pipeline_completed", "orchestrator", total_tokens=5000)

    saved_path = tracer.save()
    assert saved_path.exists()
    loaded = json.loads(saved_path.read_text())
    assert len(loaded) == 5
    print(f"Saved {len(loaded)} events to {saved_path}")
    print("SMOKE TEST PASSED")
