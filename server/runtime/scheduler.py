from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from ..inference.base import InferenceBackend

EventEmitter = Callable[[str, dict[str, Any]], Awaitable[None]]


class QueueFullError(RuntimeError):
    status_code = 429


@dataclass(slots=True)
class SchedulerSnapshot:
    active: int
    queued: int
    max_queue: int
    completed: int
    failed: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class InferenceScheduler:
    """Serialize every model call and apply bounded backpressure."""

    def __init__(self, backend: InferenceBackend, max_queue: int = 4) -> None:
        self.backend = backend
        self.max_queue = max_queue
        self._semaphore = asyncio.Semaphore(1)
        self._state_lock = asyncio.Lock()
        self._active = 0
        self._queued = 0
        self._completed = 0
        self._failed = 0

    async def snapshot(self) -> SchedulerSnapshot:
        async with self._state_lock:
            return SchedulerSnapshot(
                active=self._active,
                queued=self._queued,
                max_queue=self.max_queue,
                completed=self._completed,
                failed=self._failed,
            )

    async def run_chat(
        self,
        payload: dict[str, Any],
        emit: EventEmitter | None = None,
    ) -> dict[str, Any]:
        async with self._slot(emit):
            return await self.backend.chat(payload)

    async def run_complete(
        self,
        payload: dict[str, Any],
        emit: EventEmitter | None = None,
    ) -> dict[str, Any]:
        async with self._slot(emit):
            return await self.backend.complete(payload)

    async def stream_chat(
        self,
        payload: dict[str, Any],
        emit: EventEmitter | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        async with self._slot(emit):
            async for chunk in self.backend.stream_chat(payload):
                yield chunk

    @asynccontextmanager
    async def _slot(self, emit: EventEmitter | None = None):
        async with self._state_lock:
            outstanding = self._active + self._queued
            if outstanding >= 1 + self.max_queue:
                raise QueueFullError("Inference queue is full. Retry later.")
            self._queued += 1
            position = self._queued if self._active else max(0, self._queued - 1)

        await self._emit(emit, "queued", {"position": position})

        acquired = False
        failed = False
        try:
            try:
                await self._semaphore.acquire()
                acquired = True
            except BaseException:
                async with self._state_lock:
                    self._queued = max(0, self._queued - 1)
                raise

            async with self._state_lock:
                self._queued = max(0, self._queued - 1)
                self._active = 1
            await self._emit(emit, "started", {"active": 1})

            try:
                yield
            except BaseException:
                failed = True
                raise
        finally:
            if acquired:
                async with self._state_lock:
                    self._active = 0
                    if failed:
                        self._failed += 1
                    else:
                        self._completed += 1
                self._semaphore.release()
                await self._emit(emit, "released", {"active": 0})

    @staticmethod
    async def _emit(
        emit: EventEmitter | None,
        name: str,
        data: dict[str, Any],
    ) -> None:
        if emit is not None:
            await emit(name, data)
