"""Typed async message passing between agents.

Each agent has its own asyncio.Queue. Messages are dataclasses so payloads
are self-documenting; an optional tracer hook (duck-typed, needs only
`log_message`) is called on every send for observability without this
module depending on the observability package.
"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Message:
    sender: str
    recipient: str
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class ResearchRequest(Message):
    query: str = ""


@dataclass(frozen=True)
class ResearchResult(Message):
    query: str = ""
    brief: str = ""


@dataclass(frozen=True)
class WritingRequest(Message):
    task: str = ""
    research_briefs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Draft(Message):
    content: str = ""
    version: int = 1


@dataclass(frozen=True)
class ReviewRequest(Message):
    draft: str = ""
    task: str = ""


@dataclass(frozen=True)
class ReviewResult(Message):
    approved: bool = False
    feedback: tuple[str, ...] = ()


@dataclass(frozen=True)
class RevisionRequest(Message):
    draft: str = ""
    feedback: tuple[str, ...] = ()
    additional_research: tuple[str, ...] = ()


class MessageTracer(Protocol):
    def log_message(self, message: Message) -> None: ...


class MessageBus:
    def __init__(self, tracer: MessageTracer | None = None) -> None:
        self._queues: dict[str, asyncio.Queue[Message]] = {}
        self._tracer = tracer

    def _queue_for(self, agent_name: str) -> asyncio.Queue[Message]:
        return self._queues.setdefault(agent_name, asyncio.Queue())

    async def send(self, message: Message) -> None:
        if self._tracer is not None:
            self._tracer.log_message(message)
        await self._queue_for(message.recipient).put(message)

    async def receive(self, agent_name: str) -> Message:
        return await self._queue_for(agent_name).get()

    def pending(self, agent_name: str) -> int:
        return self._queue_for(agent_name).qsize()


if __name__ == "__main__":
    class _PrintTracer:
        def log_message(self, message: Message) -> None:
            print(f"[trace] {type(message).__name__}: {message.sender} -> {message.recipient}")

    async def _smoke_test() -> None:
        bus = MessageBus(tracer=_PrintTracer())
        await bus.send(ResearchRequest(sender="orchestrator", recipient="research_agent", query="LoRA fine-tuning"))
        await bus.send(Draft(sender="writer_agent", recipient="reviewer_agent", content="draft text", version=1))

        assert bus.pending("research_agent") == 1
        msg = await bus.receive("research_agent")
        assert isinstance(msg, ResearchRequest)
        assert msg.query == "LoRA fine-tuning"

        draft_msg = await bus.receive("reviewer_agent")
        assert isinstance(draft_msg, Draft)
        assert draft_msg.version == 1

        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
