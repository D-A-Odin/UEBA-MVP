"""Normalisation: raw log records become SecurityEvent objects."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ueba.domain.events import SecurityEvent

NOT_JSON = "not_json"
NOT_AN_OBJECT = "not_an_object"


class InvalidEvent(Exception):
    """A raw record that cannot be turned into a SecurityEvent."""

    def __init__(self, reason: str, raw: Any) -> None:
        super().__init__(f"{reason}: {raw!r}")
        self.reason = reason
        self.raw = raw


def _offending_field(error: ValueError) -> str:
    """Validation errors name the offending field first, in quotes."""
    return str(error).split(" ", 1)[0].strip("'")


@dataclass
class ParseReport:
    """Running tally of what the normaliser accepted and why it rejected the rest."""

    accepted: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    samples: list[InvalidEvent] = field(default_factory=list)
    sample_limit: int = 5

    @property
    def total(self) -> int:
        return self.accepted + sum(self.rejected.values())

    def note(self, error: InvalidEvent) -> None:
        self.rejected[error.reason] += 1
        if len(self.samples) < self.sample_limit:
            self.samples.append(error)


class Normalizer:
    """Validates raw records.

    A malformed record is counted in ``report`` and raised as InvalidEvent, so a
    stream keeps flowing past broken input.
    """

    def __init__(self, report: ParseReport | None = None) -> None:
        self.report = report or ParseReport()

    def parse(self, raw: Any) -> SecurityEvent:
        if not isinstance(raw, dict):
            error = InvalidEvent(NOT_AN_OBJECT, raw)
            self.report.note(error)
            raise error
        try:
            event = SecurityEvent.from_dict(raw)
        except ValueError as exc:
            invalid = InvalidEvent(_offending_field(exc), raw)
            self.report.note(invalid)
            raise invalid from exc
        self.report.accepted += 1
        return event

    def parse_line(self, line: str | bytes) -> SecurityEvent:
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            invalid = InvalidEvent(NOT_JSON, line)
            self.report.note(invalid)
            raise invalid from exc
        return self.parse(raw)
