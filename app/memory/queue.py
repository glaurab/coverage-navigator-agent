"""A bounded background queue for work that must not delay a reply.

Memory generation is the case this exists for. Writing a turn to Memory Bank is
a network round trip to a service that then does LLM extraction; awaiting it
inside ``after_agent_callback`` puts that latency between the model finishing
its sentence and the person seeing it. The write is also not something the
person is waiting for -- it pays off in their *next* conversation -- so the
right place for it is off the response path entirely.

Three properties, and the reasoning for each:

**Bounded.** ``maxsize`` is a hard cap and a full queue drops the newest item
rather than blocking the caller. An unbounded queue behind a service that has
started timing out is a container that runs out of memory in the middle of the
outage it was supposed to survive -- and the thing being lost is a convenience
for a future session, not the answer someone is waiting on. Drops are counted
and logged so the loss is visible rather than silent.

**Retried.** A memory write that fails once has usually hit a transient error.
Attempts back off exponentially and then give up; the alternative, retrying
forever, is the unbounded queue again wearing a different hat.

**Drainable.** :meth:`BackgroundWriteQueue.drain` is what makes any of this
testable: a test can submit work, drain, and assert on what happened, without
sleeping and hoping.

Nothing here is memory-specific. It is a queue.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Final

logger = logging.getLogger(__name__)

DEFAULT_MAX_PENDING: Final = 64
"""Items allowed to wait at once.

Sized against the container: ``container_concurrency`` is 9, so 64 is roughly
seven turns' worth of backlog per in-flight conversation. Past that the service
is not slow, it is down."""

DEFAULT_WORKERS: Final = 2
"""Concurrent writers. Enough that one slow call does not stall the queue, few
enough that a retry storm cannot become the reason the service is slow."""

DEFAULT_MAX_ATTEMPTS: Final = 3
DEFAULT_BACKOFF_SECONDS: Final = 0.5

Work = Callable[[], Awaitable[None]]


@dataclass
class QueueStats:
    """Counters describing what the queue has done.

    Categories and counts only -- never the work itself, which for this queue
    is conversation text. Safe to log, and specific enough that "memory writes
    are being dropped" is a thing monitoring can see.
    """

    submitted: int = 0
    completed: int = 0
    dropped: int = 0
    failed: int = 0
    retried: int = 0

    def as_dict(self) -> dict[str, int]:
        """Return the counters as a plain dict, for logging."""
        return {
            "submitted": self.submitted,
            "completed": self.completed,
            "dropped": self.dropped,
            "failed": self.failed,
            "retried": self.retried,
        }


@dataclass
class BackgroundWriteQueue:
    """Runs submitted coroutines on background workers, off the caller's path.

    Attributes:
        name: Used in log lines to say which queue is talking.
        max_pending: Items allowed to wait before submissions are dropped.
        workers: Number of concurrent worker tasks.
        max_attempts: Total attempts per item, including the first.
        backoff_seconds: Delay before the second attempt; doubles after that.
    """

    name: str
    max_pending: int = DEFAULT_MAX_PENDING
    workers: int = DEFAULT_WORKERS
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS
    stats: QueueStats = field(default_factory=QueueStats)

    _queue: asyncio.Queue[tuple[str, Work]] | None = field(default=None, init=False)
    _tasks: list[asyncio.Task[None]] = field(default_factory=list, init=False)
    _loop: asyncio.AbstractEventLoop | None = field(default=None, init=False)

    @property
    def pending(self) -> int:
        """Items waiting or in flight."""
        return 0 if self._queue is None else self._queue.qsize()

    def submit(self, work: Work, *, label: str) -> bool:
        """Hand a coroutine factory to the background workers.

        Returns immediately. The caller learns nothing about whether the work
        succeeded -- that is the point -- only whether it was accepted.

        Args:
            work: A zero-argument callable returning the coroutine to run. A
                factory rather than a coroutine so a retry can call it again;
                an already-created coroutine can only be awaited once.
            label: Short identifier for log lines. Must not contain user data.

        Returns:
            True if the work was queued, False if the queue was full or there
            was no running event loop to run it on.
        """
        try:
            self._ensure_running()
        except RuntimeError:
            # No running loop: a synchronous caller outside the server. There
            # is nowhere to run background work, and pretending otherwise
            # would leave a coroutine that is never awaited.
            self.stats.dropped += 1
            logger.warning("%s: no running event loop, dropped %s", self.name, label)
            return False

        assert self._queue is not None
        try:
            self._queue.put_nowait((label, work))
        except asyncio.QueueFull:
            self.stats.dropped += 1
            logger.warning(
                "%s: queue full at %d, dropped %s",
                self.name,
                self.max_pending,
                label,
            )
            return False
        self.stats.submitted += 1
        return True

    async def drain(self, timeout: float = 30.0) -> bool:
        """Wait for the queue to empty.

        For shutdown and for tests. Not called on the request path -- a request
        that waits for the background queue has undone the queue.

        Args:
            timeout: Seconds to wait before giving up.

        Returns:
            True if the queue emptied, False if the timeout expired first.
        """
        if self._queue is None:
            return True
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except TimeoutError:
            logger.warning(
                "%s: drain timed out with %d pending", self.name, self.pending
            )
            return False
        return True

    async def aclose(self) -> None:
        """Drain, then stop the workers."""
        await self.drain()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        self._queue = None
        self._loop = None

    def _ensure_running(self) -> None:
        """Create the queue and workers, or rebuild them for a new loop.

        Raises:
            RuntimeError: If there is no running event loop.
        """
        loop = asyncio.get_running_loop()
        if self._loop is loop and self._queue is not None:
            return
        # A different loop means a different process lifetime -- in practice a
        # new test. Anything queued on the old one is unreachable, so start
        # clean rather than putting work somewhere nothing will read it.
        self._queue = asyncio.Queue(maxsize=self.max_pending)
        self._loop = loop
        self._tasks = [
            loop.create_task(self._worker(), name=f"{self.name}-{i}")
            for i in range(self.workers)
        ]

    async def _worker(self) -> None:
        """Take items off the queue and run them, retrying transient failures."""
        assert self._queue is not None
        queue = self._queue
        while True:
            label, work = await queue.get()
            try:
                await self._run_with_retries(label, work)
            finally:
                queue.task_done()

    async def _run_with_retries(self, label: str, work: Work) -> None:
        """Run one item, backing off between attempts, swallowing the failure."""
        delay = self.backoff_seconds
        for attempt in range(1, self.max_attempts + 1):
            try:
                await work()
            except asyncio.CancelledError:
                raise
            except Exception:
                if attempt == self.max_attempts:
                    self.stats.failed += 1
                    logger.exception(
                        "%s: %s failed after %d attempts", self.name, label, attempt
                    )
                    return
                self.stats.retried += 1
                logger.warning(
                    "%s: %s failed on attempt %d, retrying", self.name, label, attempt
                )
                await asyncio.sleep(delay)
                delay *= 2
            else:
                self.stats.completed += 1
                return


__all__ = [
    "DEFAULT_BACKOFF_SECONDS",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MAX_PENDING",
    "DEFAULT_WORKERS",
    "BackgroundWriteQueue",
    "QueueStats",
]
