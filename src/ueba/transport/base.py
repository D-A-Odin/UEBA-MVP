"""What a transport has to do, whoever provides it: queues in memory or Apache Kafka."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

RAW = "security_events_raw"
ENRICHED = "security_events_enriched"
SCORED = "security_events_scored"
TOPICS = (RAW, ENRICHED, SCORED)


@dataclass(frozen=True, slots=True)
class Message:
    """One record on a topic.

    key: what the record is about — the user. A broker keeps every record of one
        key in one partition, so they are read in the order they were sent.
    value: a JSON document as bytes.
    offset: the record's place on its topic, from 0.
    sent_at: the wall-clock time it was sent, in seconds: the start of its latency.
    """

    topic: str
    key: str
    value: bytes
    offset: int
    sent_at: float


def encode(document: Any) -> bytes:
    return json.dumps(document, ensure_ascii=False).encode("utf-8")


def decode(value: bytes | str) -> Any:
    return json.loads(value)


class Producer(Protocol):
    def send(self, topic: str, key: str, value: bytes) -> None: ...

    def flush(self) -> None: ...


class Consumer(Protocol):
    def poll(self, limit: int, timeout: float) -> Sequence[Message]:
        """Up to ``limit`` records in the order they were sent.

        Waits up to ``timeout`` seconds for the first one; the rest are taken
        without waiting, so a busy stream comes in batches and a quiet one at once.
        """
        ...

    def acknowledge(self) -> None:
        """The records polled so far count as processed."""
        ...
