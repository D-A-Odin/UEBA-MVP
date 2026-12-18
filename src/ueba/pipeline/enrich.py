"""In-process enrichment of raw event streams: files, tests and experiments."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from .baseline import Baseline
from .features import EnrichedEvent, FeatureConfig, FeatureExtractor
from .normalize import InvalidEvent, Normalizer, ParseReport


class Enricher:
    """Normalisation and feature extraction in one pass: raw records in, enriched events out."""

    def __init__(self, baseline: Baseline, config: FeatureConfig | None = None) -> None:
        self._baseline = baseline
        self.normalizer = Normalizer()
        self.extractor = FeatureExtractor(baseline, config)

    @property
    def baseline(self) -> Baseline:
        """The profiles and the environment the features are computed against."""
        return self._baseline

    @property
    def report(self) -> ParseReport:
        return self.normalizer.report

    def process(self, raw: Any) -> EnrichedEvent | None:
        """Enrich one raw record; a malformed one is counted and skipped."""
        try:
            event = self.normalizer.parse(raw)
        except InvalidEvent:
            return None
        return self.extractor.process(event)

    def process_line(self, line: str | bytes) -> EnrichedEvent | None:
        try:
            event = self.normalizer.parse_line(line)
        except InvalidEvent:
            return None
        return self.extractor.process(event)


def raw_lines(path: str | Path) -> Iterator[str]:
    """Non-empty lines of a JSONL file."""
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                yield line


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Write one JSON object per line; returns the number of records."""
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def enrich_lines(
    lines: Iterable[str | bytes], baseline: Baseline, config: FeatureConfig | None = None
) -> tuple[list[EnrichedEvent], ParseReport]:
    """Enrich raw lines in order; malformed ones are dropped and tallied in the report."""
    enricher = Enricher(baseline, config)
    enriched = []
    for line in lines:
        item = enricher.process_line(line)
        if item is not None:
            enriched.append(item)
    return enriched, enricher.report


def enrich_file(
    data_path: str | Path, baseline_path: str | Path, out_path: str | Path
) -> tuple[int, ParseReport]:
    """Read raw JSONL events, enrich them and write the result as JSONL."""
    baseline = Baseline.load(baseline_path)
    enriched, report = enrich_lines(raw_lines(data_path), baseline)
    written = write_jsonl(out_path, (item.to_dict() for item in enriched))
    return written, report
