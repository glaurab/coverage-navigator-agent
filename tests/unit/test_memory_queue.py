"""The background write queue: what it guarantees when the write goes wrong.

The happy path is one assertion and it is the least interesting thing here. A
queue in front of a network service earns its place in the failure cases, and
the three this one is built around are all tested below: the service is down and
the backlog must not grow without limit, the call failed once and should be
tried again, and there is no event loop at all because something called the
agent synchronously.

Each test builds its own queue rather than touching ``MEMORY_QUEUE``. The module
singleton is shared process-wide and its counters are cumulative; asserting on
them from a test suite that runs in any order is how a green suite starts
depending on the order.

``backoff_seconds`` is zeroed everywhere except the one test that measures it.
The production value is half a second and three attempts, which is correct in a
container and is thirty seconds of a test suite sleeping.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from app.memory.queue import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_PENDING,
    DEFAULT_WORKERS,
    BackgroundWriteQueue,
    QueueStats,
)


def _queue(**overrides: object) -> BackgroundWriteQueue:
    """A queue with production defaults except the ones a test needs changed."""
    kwargs: dict[str, object] = {"name": "test", "backoff_seconds": 0.0}
    kwargs.update(overrides)
    return BackgroundWriteQueue(**kwargs)  # type: ignore[arg-type]


# --- The point of the thing ----------------------------------------------------


@pytest.mark.asyncio
async def test_submit_returns_before_the_work_runs() -> None:
    """The whole reason this exists: the caller does not wait for the write."""
    queue = _queue()
    ran = asyncio.Event()

    async def work() -> None:
        ran.set()

    assert queue.submit(work, label="turn:1") is True
    assert not ran.is_set(), "submit awaited the work it was meant to defer"

    assert await queue.drain(timeout=5.0)
    assert ran.is_set()
    assert queue.stats.completed == 1
    await queue.aclose()


@pytest.mark.asyncio
async def test_work_is_a_factory_so_every_item_runs_once() -> None:
    """Submitting the same callable repeatedly must run it repeatedly.

    A coroutine can only be awaited once, which is why ``submit`` takes a
    factory. If that ever regressed to taking a coroutine, this is the shape
    that would break -- and it is the shape a loop over a batch of turns has.
    """
    queue = _queue()
    runs: list[int] = []

    async def work() -> None:
        runs.append(1)

    for i in range(5):
        assert queue.submit(work, label=f"turn:{i}")

    assert await queue.drain(timeout=5.0)
    assert len(runs) == 5
    assert queue.stats.completed == 5
    await queue.aclose()


# --- When the write fails ------------------------------------------------------


@pytest.mark.asyncio
async def test_a_transient_failure_is_retried_until_it_succeeds() -> None:
    """Two failures then a success counts as one completion, not one failure."""
    queue = _queue()
    attempts = 0

    async def flaky() -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError("transient")

    assert queue.submit(flaky, label="turn:flaky")
    assert await queue.drain(timeout=5.0)

    assert attempts == 3
    assert queue.stats.retried == 2
    assert queue.stats.completed == 1
    assert queue.stats.failed == 0
    await queue.aclose()


@pytest.mark.asyncio
async def test_a_permanent_failure_gives_up_and_never_reaches_the_caller() -> None:
    """Bounded attempts, and the exception dies in the worker.

    An exception escaping here would surface as an unretrieved task exception on
    an event loop the request has already left -- a log line nobody can trace
    back to a turn, in exchange for a memory write nobody was waiting for.
    """
    queue = _queue(max_attempts=DEFAULT_MAX_ATTEMPTS)
    attempts = 0

    async def broken() -> None:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("permanent")

    assert queue.submit(broken, label="turn:broken")
    assert await queue.drain(timeout=5.0)

    assert attempts == DEFAULT_MAX_ATTEMPTS
    assert queue.stats.failed == 1
    assert queue.stats.completed == 0
    # The worker survived to take the next item.
    ran = asyncio.Event()

    async def work() -> None:
        ran.set()

    assert queue.submit(work, label="turn:after")
    assert await queue.drain(timeout=5.0)
    assert ran.is_set()
    await queue.aclose()


@pytest.mark.asyncio
async def test_backoff_grows_between_attempts() -> None:
    """The delay doubles, so a struggling service is not hammered flat."""
    queue = _queue(backoff_seconds=0.02, max_attempts=3)
    loop = asyncio.get_running_loop()
    stamps: list[float] = []

    async def failing() -> None:
        stamps.append(loop.time())
        raise ConnectionError("transient")

    assert queue.submit(failing, label="turn:slow")
    assert await queue.drain(timeout=5.0)

    assert len(stamps) == 3
    first_gap = stamps[1] - stamps[0]
    second_gap = stamps[2] - stamps[1]
    assert first_gap >= 0.02
    assert second_gap > first_gap
    await queue.aclose()


# --- When the service is down --------------------------------------------------


@pytest.mark.asyncio
async def test_a_full_queue_drops_rather_than_growing() -> None:
    """The bound is a hard cap, and the drop is counted.

    Built with no workers, which is the steady state this guards against: the
    downstream service has stopped consuming and submissions keep arriving.
    """
    queue = _queue(max_pending=2, workers=0)

    async def work() -> None:  # pragma: no cover - never consumed
        raise AssertionError("no worker should run this")

    assert queue.submit(work, label="turn:1") is True
    assert queue.submit(work, label="turn:2") is True
    assert queue.submit(work, label="turn:3") is False

    assert queue.pending == 2
    assert queue.stats.submitted == 2
    assert queue.stats.dropped == 1


@pytest.mark.asyncio
async def test_a_full_queue_says_so_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A silent drop is a memory that never existed and nobody knows why."""
    queue = _queue(max_pending=1, workers=0)

    async def work() -> None:  # pragma: no cover - never consumed
        raise AssertionError("no worker should run this")

    queue.submit(work, label="turn:1")
    with caplog.at_level(logging.WARNING, logger="app.memory.queue"):
        queue.submit(work, label="turn:2")

    assert "queue full" in caplog.text
    assert "turn:2" in caplog.text


def test_submitting_without_an_event_loop_is_refused_not_crashed() -> None:
    """A synchronous caller gets ``False``, not a never-awaited coroutine.

    Deliberately not an async test. This is the local-script and eval path,
    where there is no server loop to run background work on.
    """
    queue = _queue()

    async def work() -> None:  # pragma: no cover - nowhere to run
        raise AssertionError("there is no loop to run this on")

    assert queue.submit(work, label="turn:loopless") is False
    assert queue.stats.dropped == 1
    assert queue.stats.submitted == 0


# --- Lifecycle -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_drain_reports_a_timeout_instead_of_hanging() -> None:
    """Shutdown has a deadline; a stuck write must not hold the container open."""
    queue = _queue(workers=1)
    release = asyncio.Event()

    async def blocked() -> None:
        await release.wait()

    assert queue.submit(blocked, label="turn:blocked")
    assert await queue.drain(timeout=0.05) is False

    release.set()
    await queue.aclose()
    assert queue.stats.completed == 1


@pytest.mark.asyncio
async def test_draining_an_untouched_queue_succeeds() -> None:
    """Nothing was ever submitted, so there is nothing to wait for."""
    queue = _queue()
    assert await queue.drain(timeout=0.01) is True


@pytest.mark.asyncio
async def test_aclose_stops_the_workers() -> None:
    """Left running, they hold a reference to a loop that is going away."""
    queue = _queue()

    async def work() -> None:
        return None

    queue.submit(work, label="turn:1")
    await queue.aclose()

    assert queue.pending == 0
    assert queue._tasks == []


def test_the_queue_survives_moving_to_a_new_event_loop() -> None:
    """Two ``asyncio.run`` calls on one queue object.

    Not a hypothetical: the singleton is a module global, and every test with
    its own loop, plus any host that restarts the loop, hits this. The old
    queue's contents are unreachable from the new loop, so it is rebuilt --
    and the counters, which are not loop-bound, keep counting.
    """
    queue = _queue()
    runs: list[str] = []

    async def cycle(tag: str) -> None:
        async def work() -> None:
            runs.append(tag)

        assert queue.submit(work, label=f"turn:{tag}")
        assert await queue.drain(timeout=5.0)
        await queue.aclose()

    asyncio.run(cycle("first"))
    asyncio.run(cycle("second"))

    assert runs == ["first", "second"]
    assert queue.stats.completed == 2


# --- Counters ------------------------------------------------------------------


def test_stats_serialise_to_plain_counts() -> None:
    """What gets logged is categories and numbers, never the work itself."""
    stats = QueueStats(submitted=3, completed=2, dropped=1, failed=0, retried=4)
    assert stats.as_dict() == {
        "submitted": 3,
        "completed": 2,
        "dropped": 1,
        "failed": 0,
        "retried": 4,
    }


def test_defaults_are_sized_for_the_container_not_for_a_test() -> None:
    """Pinned because they were reasoned from ``container_concurrency``.

    A future edit that makes the queue unbounded, or single-worker, should have
    to change a test that says why the number is what it is.
    """
    assert DEFAULT_MAX_PENDING == 64
    assert DEFAULT_WORKERS == 2
    assert DEFAULT_MAX_ATTEMPTS == 3

    queue = BackgroundWriteQueue(name="defaults")
    assert queue.max_pending == DEFAULT_MAX_PENDING
    assert queue.workers == DEFAULT_WORKERS
    assert queue.max_attempts == DEFAULT_MAX_ATTEMPTS
