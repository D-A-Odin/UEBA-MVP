"""The dataset played back onto a transport: as it happened, or faster."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ueba.domain.events import SecurityEvent
from ueba.transport.base import RAW, Producer, encode


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    """How fast the past goes by.

    speed: 0 sends everything as fast as the readers keep up; 1 is the pace it
        happened; 3600 plays an hour of the dataset in a second.
    """

    speed: float = 0.0

    def __post_init__(self) -> None:
        if self.speed < 0:
            raise ValueError(f"replay.speed must not be negative, got {self.speed}")


class Replayer:
    """Sends raw records in time order, paced by their own timestamps.

    Every record is keyed by its user, so a partitioning broker keeps the events
    of one user in order.
    """

    def __init__(
        self,
        producer: Producer,
        config: ReplayConfig = ReplayConfig(),
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._producer = producer
        self._config = config
        self._sleep = sleep
        self._clock = clock

    def run(self, events: Iterable[SecurityEvent]) -> int:
        """Send every event as it comes due; returns how many were sent."""
        started = self._clock()
        first: object | None = None
        sent = 0
        for event in events:
            if first is None:
                first = event.timestamp
            if self._config.speed:  # a record is due so many seconds after the first one
                due = (event.timestamp - first).total_seconds() / self._config.speed
                if (wait := due - (self._clock() - started)) > 0:
                    self._sleep(wait)
            self._producer.send(RAW, event.user_id, encode(event.to_dict()))
            sent += 1
        self._producer.flush()
        return sent
