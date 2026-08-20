"""Context that outlives a turn: in-session compaction and cross-session memory.

Two mechanisms with different jobs, kept in separate modules because conflating
them is the usual mistake:

* :mod:`app.memory.compaction` shortens the conversation you are in. It keeps
  the full case detail, because it never leaves the session.
* :mod:`app.memory.writer` carries a thin layer of continuity into the *next*
  conversation, through Memory Bank. It is scrubbed, topic-gated and expiring,
  because it does leave.

:mod:`app.memory.queue` is the plumbing under the second one, and is generic.
"""

from app.memory.compaction import MeasuredSummarizer
from app.memory.queue import BackgroundWriteQueue, QueueStats
from app.memory.writer import MEMORY_QUEUE, memorable_events, remember_turn

__all__ = [
    "MEMORY_QUEUE",
    "BackgroundWriteQueue",
    "MeasuredSummarizer",
    "QueueStats",
    "memorable_events",
    "remember_turn",
]
