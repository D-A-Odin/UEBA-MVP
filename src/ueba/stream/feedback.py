"""Feedback on past events: the verdicts an analyst gives, a day late."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Protocol

from ueba.domain.events import SecurityEvent


class Feedback(Protocol):
    def take(self, now: datetime) -> Sequence[SecurityEvent]:
        """The events whose verdict has arrived by ``now``, in event time; each of them once."""
        ...


class FeedbackStore:
    """Verdicts in memory, handed out by the time of the event they are about.

    An event's verdict is due ``delay`` after the event. ``take(now)`` hands out
    every verdict due by ``now``, each once: the same event time gives the same
    verdicts, whatever the pace of the stream. The labels never reach the scoring
    itself: only a service that adapts asks for them.
    """

    def __init__(self, events: Iterable[SecurityEvent], delay: timedelta) -> None:
        self._delay = delay
        ordered = sorted(events, key=lambda event: event.timestamp)
        self._moments = [event.timestamp for event in ordered]
        self._events = list(ordered)

    def take(self, now: datetime) -> Sequence[SecurityEvent]:
        due = bisect_right(self._moments, now - self._delay)
        handed_out = self._events[:due]
        del self._events[:due]
        del self._moments[:due]
        return handed_out

    def __len__(self) -> int:
        return len(self._events)
