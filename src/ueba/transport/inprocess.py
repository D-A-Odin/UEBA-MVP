"""Queues in memory behind the transport interface: the stream runs end to end without a broker.

Every topic is one queue, so a reader gets the records exactly in the order
they were sent. A record is gone once read: nothing is replayed after a crash,
the way a committed offset is gone in Kafka.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from collections.abc import Callable, Sequence

from .base import Message


class _Topic:
    """The queue of one topic, with a counter for the offsets."""

    def __init__(self, name: str, clock: Callable[[], float]) -> None:
        self.name = name
        self._queue: queue.Queue[Message] = queue.Queue()
        self._offsets = itertools.count()
        self._lock = threading.Lock()
        self._clock = clock

    def put(self, key: str, value: bytes) -> Message:
        with self._lock:  # the offset and the time of sending belong together
            message = Message(self.name, key, value, next(self._offsets), self._clock())
        self._queue.put(message)
        return message

    def take(self, limit: int, timeout: float) -> list[Message]:
        """Up to ``limit`` records; waits up to ``timeout`` seconds for the first one."""
        try:
            first = self._queue.get(timeout=max(timeout, 0.0))
        except queue.Empty:
            return []
        rest = [first]
        while len(rest) < limit:
            try:
                rest.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return rest

    def __len__(self) -> int:
        return self._queue.qsize()


class InProcessBroker:
    """Topics as queues in the memory of one process."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._topics: dict[str, _Topic] = {}
        self._clock = clock

    def topic(self, name: str) -> _Topic:
        if name not in self._topics:
            self._topics[name] = _Topic(name, self._clock)
        return self._topics[name]

    def producer(self) -> InProcessProducer:
        return InProcessProducer(self)

    def consumer(self, topic: str) -> InProcessConsumer:
        return InProcessConsumer(self.topic(topic))

    def pending(self, topic: str) -> int:
        """Records sent to the topic and not read yet."""
        return len(self.topic(topic))


class InProcessProducer:
    def __init__(self, broker: InProcessBroker) -> None:
        self._broker = broker

    def send(self, topic: str, key: str, value: bytes) -> None:
        self._broker.topic(topic).put(key, value)

    def flush(self) -> None:
        return None  # every record was queued as it was sent


class InProcessConsumer:
    def __init__(self, topic: _Topic) -> None:
        self._topic = topic

    def poll(self, limit: int, timeout: float) -> Sequence[Message]:
        return self._topic.take(limit, timeout)

    def acknowledge(self) -> None:
        return None  # a record is dropped as it is read
