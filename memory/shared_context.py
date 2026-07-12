"""Thread/coroutine-safe shared state store for agent collaboration.

Agents read/write named slots (e.g. "research:0", "draft:v1"). Every write
is appended to history rather than overwriting, so the full provenance of
a pipeline run can be reconstructed and logged.
"""
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ContextEntry:
    slot: str
    value: Any
    timestamp: float


class SharedContext:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._history: list[ContextEntry] = []
        self._latest: dict[str, Any] = {}

    async def write(self, slot: str, value: Any) -> None:
        async with self._lock:
            self._history.append(ContextEntry(slot=slot, value=value, timestamp=time.time()))
            self._latest[slot] = value

    async def read(self, slot: str) -> Any | None:
        async with self._lock:
            return self._latest.get(slot)

    async def read_prefixed(self, prefix: str) -> dict[str, Any]:
        async with self._lock:
            return {k: v for k, v in self._latest.items() if k.startswith(prefix)}

    async def snapshot(self) -> dict[str, Any]:
        async with self._lock:
            return dict(self._latest)

    async def history(self, slot: str | None = None) -> list[ContextEntry]:
        async with self._lock:
            if slot is None:
                return list(self._history)
            return [e for e in self._history if e.slot == slot]

    def serialize(self) -> str:
        return json.dumps([asdict(e) for e in self._history], indent=2, default=str)


if __name__ == "__main__":
    async def _smoke_test() -> None:
        ctx = SharedContext()
        await ctx.write("research:0", "LoRA freezes base weights.")
        await ctx.write("research:1", "RAG retrieves before generating.")
        await ctx.write("research:0", "LoRA freezes base weights and injects adapters.")

        assert await ctx.read("research:0") == "LoRA freezes base weights and injects adapters."
        assert len(await ctx.history("research:0")) == 2
        assert len(await ctx.read_prefixed("research:")) == 2

        snap = await ctx.snapshot()
        print("snapshot:", snap)
        print("serialized history:\n", ctx.serialize())
        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
