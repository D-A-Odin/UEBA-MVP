"""Scored events as lines of JSON: the sink of a demonstration that needs no database."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class JsonlSink:
    """One JSON object per line, written as the records come in."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.written = 0
        self._stream = open(self.path, "w", encoding="utf-8", newline="\n")

    def write(self, records: Sequence[Mapping[str, Any]]) -> None:
        for record in records:
            self._stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.written += len(records)
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()


class CountingSink:
    """Keeps nothing but the count and the records' ids: for runs that only measure."""

    def __init__(self) -> None:
        self.written = 0

    def write(self, records: Sequence[Mapping[str, Any]]) -> None:
        self.written += len(records)

    def close(self) -> None:
        return None


class MemorySink:
    """Keeps every record as it came: for runs that look at what came out."""

    def __init__(self) -> None:
        self.records: list[Mapping[str, Any]] = []

    @property
    def written(self) -> int:
        return len(self.records)

    def write(self, records: Sequence[Mapping[str, Any]]) -> None:
        self.records += list(records)

    def close(self) -> None:
        return None
