"""The stream without a broker: queues in memory, the replay, the services and the whole run."""

import json
import threading
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ueba.cli import main
from ueba.domain.events import EventStatus, EventType, Label, SecurityEvent
from ueba.generator.timeline import Dataset, build_dataset
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.enrich import Enricher
from ueba.pipeline.features import EnrichedEvent, Features
from ueba.pipeline.learning import ProfileLearningConfig
from ueba.pipeline.risk.adaptation import AdaptationConfig
from ueba.pipeline.risk.ml import SilentScorer
from ueba.pipeline.risk.model import ScoredEvent
from ueba.pipeline.runner import RiskPipeline, alert_counts, score_lines
from ueba.storage.jsonl import CountingSink, JsonlSink, MemorySink
from ueba.stream.feedback import FeedbackStore
from ueba.stream.replay import ReplayConfig, Replayer
from ueba.stream.run import read_lines, run_stream
from ueba.stream.services import EnricherService, ScorerService, WriterService
from ueba.transport.base import ENRICHED, RAW, SCORED, decode, encode
from ueba.transport.inprocess import InProcessBroker

ROOT = Path(__file__).resolve().parents[1]
START = datetime(2026, 3, 2, 9, tzinfo=UTC)
OBSERVABLE = {
    "event_id",
    "user_id",
    "event_type",
    "timestamp",
    "ip_address",
    "device_id",
    "action",
    "status",
    "resource",
    "size_bytes",
}


def event(index: int, **fields) -> SecurityEvent:
    """An ordinary read at the office desk, a minute after the previous one."""
    return SecurityEvent(
        event_id=f"evt_{index:04d}",
        user_id=fields.get("user_id", f"user_{index % 3:03d}"),
        event_type=EventType.FILE_ACCESS,
        timestamp=fields.get("timestamp", START + timedelta(minutes=index)),
        ip_address="192.168.1.10",
        device_id="dev_001",
        action="read_file",
        status=EventStatus.SUCCESS,
        resource="shared/templates",
        size_bytes=None,
        label=fields.get("label", Label.NORMAL),
        scenario_id="brute_force_01" if fields.get("label") is Label.ATTACK else None,
        attack_type="brute_force" if fields.get("label") is Label.ATTACK else None,
    )


def line_of(item: SecurityEvent) -> str:
    return json.dumps(item.to_dict(), ensure_ascii=False)


class FakeClock:
    """A clock that only moves when somebody sleeps."""

    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class RecordingProducer:
    """A producer that keeps what it was told to send."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, bytes]] = []
        self.flushed = 0

    def send(self, topic: str, key: str, value: bytes) -> None:
        self.sent.append((topic, key, value))

    def flush(self) -> None:
        self.flushed += 1


def records(broker: InProcessBroker, topic: str) -> list[dict]:
    """Everything a topic holds, as documents, in order."""
    consumer = broker.consumer(topic)
    found = []
    while messages := consumer.poll(100, 0):
        found += [decode(message.value) for message in messages]
    return found


def raw_topic(broker: InProcessBroker, lines: list[str]) -> object:
    """Load raw records into the broker; returns the consumer to read them with."""
    producer = broker.producer()
    for line in lines:
        producer.send(RAW, "", line.encode("utf-8"))
    return broker.consumer(RAW)


@pytest.fixture(scope="module")
def small(small_org) -> Dataset:
    return build_dataset(small_org(), seed=42)


@pytest.fixture
def baseline(small) -> Baseline:
    return Baseline.from_dict(small.baseline)


@pytest.fixture
def lines(small) -> list[str]:
    return [line_of(item) for item in small.events]


# --- the transport ---------------------------------------------------------------


def test_records_are_read_in_the_order_they_were_sent():
    clock = FakeClock()
    broker = InProcessBroker(clock=clock)
    producer = broker.producer()
    for index in range(3):
        producer.send(RAW, f"user_{index}", encode({"n": index}))

    messages = broker.consumer(RAW).poll(10, 0)

    assert [(message.key, message.offset, decode(message.value)) for message in messages] == [
        ("user_0", 0, {"n": 0}),
        ("user_1", 1, {"n": 1}),
        ("user_2", 2, {"n": 2}),
    ]
    assert all(message.topic == RAW and message.sent_at == 100.0 for message in messages)
    assert broker.pending(RAW) == 0  # read records are gone: nothing is played again


def test_poll_takes_at_most_a_batch_and_waits_only_for_the_first_record():
    broker = InProcessBroker(clock=FakeClock())
    producer = broker.producer()
    for index in range(10):
        producer.send(RAW, "user_001", encode({"n": index}))
    consumer = broker.consumer(RAW)

    first = consumer.poll(4, 0)
    second = consumer.poll(4, 0)
    third = consumer.poll(4, 0)

    assert [decode(message.value)["n"] for message in first + second + third] == list(range(10))
    assert (len(first), len(second), len(third)) == (4, 4, 2)
    assert consumer.poll(4, 0.01) == []  # nothing left: the wait ends empty-handed

    threading.Timer(0.05, producer.send, args=(RAW, "user_001", b"{}")).start()
    assert consumer.poll(4, 0.01) == []  # too early for it
    (late,) = consumer.poll(4, 1.0)  # the first record is waited for, then taken
    assert decode(late.value) == {}


def test_topics_do_not_mix_their_records():
    broker = InProcessBroker(clock=FakeClock())
    producer = broker.producer()
    producer.send(RAW, "user_001", b"{}")
    producer.send(ENRICHED, "user_001", b"{}")
    producer.flush()

    assert (broker.pending(RAW), broker.pending(ENRICHED), broker.pending(SCORED)) == (1, 1, 0)
    assert records(broker, RAW) == [{}] and records(broker, ENRICHED) == [{}]


def test_documents_survive_the_wire_with_russian_text():
    document = {"resource": "общие/шаблоны", "n": 1}

    assert decode(encode(document)) == document


def test_an_enriched_event_round_trips_without_its_ground_truth(small, baseline):
    item = Enricher(baseline).process_line(line_of(small.events[-1]))

    back = EnrichedEvent.from_dict(decode(encode(item.wire())))

    assert back.features == item.features
    assert back.event.event_id == item.event.event_id
    assert set(item.wire()["event"]) == OBSERVABLE  # the scorer sees no label, no scenario
    assert back.event.label is Label.NORMAL and back.event.scenario_id is None


def test_a_feature_vector_with_a_missing_or_an_unknown_feature_is_rejected(small, baseline):
    full = Enricher(baseline).process_line(line_of(small.events[0])).features.to_dict()

    assert Features.from_dict(full).to_dict() == full
    with pytest.raises(ValueError, match="missing \\['login_hour'\\]"):
        Features.from_dict({name: value for name, value in full.items() if name != "login_hour"})
    with pytest.raises(ValueError, match="unknown \\['typo'\\]"):
        Features.from_dict({**full, "typo": 1})


# --- the replay ------------------------------------------------------------------


def test_the_replay_paces_the_records_by_their_own_timestamps():
    clock, producer = FakeClock(), RecordingProducer()
    events = [
        event(0),
        event(1, timestamp=START + timedelta(hours=1)),
        event(2, timestamp=START + timedelta(hours=3)),
    ]

    count = Replayer(producer, ReplayConfig(speed=3600), clock.sleep, clock).run(events)

    assert count == 3 and producer.flushed == 1
    assert clock.slept == [
        1.0,
        2.0,
    ]  # an hour per second: the second is due a second after the first
    assert [(topic, key) for topic, key, _ in producer.sent] == [
        (RAW, "user_000"),
        (RAW, "user_001"),
        (RAW, "user_002"),
    ]
    assert decode(producer.sent[0][2]) == json.loads(line_of(events[0]))


def test_without_a_pace_the_replay_sends_everything_at_once():
    clock, producer = FakeClock(), RecordingProducer()
    events = [event(index, timestamp=START + timedelta(days=index)) for index in range(5)]

    Replayer(producer, ReplayConfig(), clock.sleep, clock).run(events)

    assert clock.slept == []
    assert [key for _, key, _ in producer.sent] == [item.user_id for item in events]


def test_a_negative_speed_is_no_pace_at_all():
    with pytest.raises(ValueError, match="replay.speed"):
        ReplayConfig(speed=-1.0)


# --- the services, one step at a time --------------------------------------------


def test_the_enricher_publishes_what_it_read_as_enriched_events(lines, baseline):
    broker = InProcessBroker(clock=FakeClock())
    raw = raw_topic(broker, lines[:7])
    direct = Enricher(baseline)  # the same work, one stage at a time
    expected = [direct.process_line(line) for line in lines[:7]]
    service = EnricherService(Enricher(baseline), broker.producer())

    read = service.step(raw, batch=7, timeout=0)

    assert read == 7
    published = records(broker, ENRICHED)
    assert [record["features"] for record in published] == [
        item.features.to_dict() for item in expected
    ]
    assert [record["event"]["user_id"] for record in published] == [
        item.event.user_id for item in expected
    ]
    assert all(set(record["event"]) == OBSERVABLE for record in published)


def test_a_malformed_record_is_counted_and_dropped(baseline):
    broker = InProcessBroker(clock=FakeClock())
    raw = raw_topic(broker, ["not json at all", '{"event_id": "evt_1"}', line_of(event(0))])
    service = EnricherService(Enricher(baseline), broker.producer())

    assert service.step(raw, batch=10, timeout=0) == 3
    assert sum(service.report.rejected.values()) == 2
    assert len(records(broker, ENRICHED)) == 1


def test_the_scorer_scores_a_batch_and_publishes_an_explanation(baseline, small_risk):
    broker = InProcessBroker(clock=FakeClock())
    raw = raw_topic(broker, [line_of(event(0)), line_of(event(1))])
    EnricherService(Enricher(baseline), broker.producer()).step(raw, batch=10, timeout=0)
    service = ScorerService(
        RiskPipeline(baseline, small_risk, ml=SilentScorer()), broker.producer()
    )

    scored = service.step(broker.consumer(ENRICHED), batch=10, timeout=0)

    assert [item.event.event_id for item in scored] == ["evt_0000", "evt_0001"]
    published = records(broker, SCORED)
    for record in published:  # no ML: the score is the two rule components, weighted
        parts = record["risk"]["components"]
        assert parts["ml"] == 0.0
        assert record["risk"]["score"] == pytest.approx(
            small_risk.weights.context * parts["context"]
            + small_risk.weights.behavioural * parts["behavioural"]
        )
    assert all(set(record) == {"event", "features", "risk"} for record in published)


class CountingScorer(SilentScorer):
    """The silent model, counting how many times it was asked."""

    def __init__(self) -> None:
        self.calls = 0

    def score_many(self, features) -> list[float]:
        self.calls += 1
        return list(super().score_many(features))


def test_a_quiet_topic_costs_the_model_nothing(baseline, small_risk):
    broker = InProcessBroker(clock=FakeClock())
    model = CountingScorer()
    service = ScorerService(RiskPipeline(baseline, small_risk, ml=model), broker.producer())

    assert service.step(broker.consumer(ENRICHED), batch=10, timeout=0) == []
    assert model.calls == 0


def test_the_writer_stores_what_it_reads_and_counts_the_alerts(baseline, small_risk):
    broker = InProcessBroker(clock=FakeClock())
    raw = raw_topic(broker, [line_of(event(0, label=Label.ATTACK))])
    EnricherService(Enricher(baseline), broker.producer()).step(raw, batch=10, timeout=0)
    scorer = ScorerService(RiskPipeline(baseline, small_risk, ml=SilentScorer()), broker.producer())
    scored = scorer.step(broker.consumer(ENRICHED), batch=10, timeout=0)
    writer = WriterService(CountingSink(), {scored[0].event.event_id: Label.ATTACK})

    stored = writer.step(broker.consumer(SCORED), batch=10, timeout=0)

    assert len(stored) == 1 and writer.stored == 1
    assert writer.alerts == {"attack": {"alerts": 0, "events": 1}}
    assert len(writer.latencies) == 1 and writer.latencies[0] >= 0.0


# --- feedback: the profiles and the weights learn ---------------------------------


def test_verdicts_are_handed_out_a_delay_after_their_events():
    """A verdict is due a delay after its event, whatever order the events came in."""
    store = FeedbackStore(
        [
            event(2, timestamp=START + timedelta(hours=25)),
            event(0),
            event(1, timestamp=START + timedelta(hours=1)),
        ],
        timedelta(hours=24),
    )

    assert len(store) == 3
    assert store.take(START + timedelta(hours=23, minutes=59)) == []
    assert [item.event_id for item in store.take(START + timedelta(hours=24))] == ["evt_0000"]
    assert store.take(START + timedelta(hours=24)) == []  # every verdict is handed out once
    assert [item.event_id for item in store.take(START + timedelta(hours=26))] == ["evt_0001"]
    assert [item.event_id for item in store.take(START + timedelta(days=3))] == ["evt_0002"]
    assert len(store) == 0


def enrich_in_steps(events, baseline, learning):
    """Every event through the enricher in batches of 200; returns the service and its records."""
    broker = InProcessBroker(clock=FakeClock())
    raw = raw_topic(broker, [line_of(item) for item in events])
    service = EnricherService(
        Enricher(baseline),
        broker.producer(),
        learning=learning,
        feedback=FeedbackStore(events, timedelta(0)) if learning else None,
    )

    published = []
    while service.step(raw, batch=200, timeout=0):
        published += records(broker, ENRICHED)
    return service, published


def test_the_enricher_learns_the_new_address_of_a_moved_user(small, baseline):
    """An address is the user's after three confirmed ordinary events from it, not before."""
    day = datetime.fromisoformat(small.drift["day"]).replace(tzinfo=UTC)
    moved = small.drift["moved_users"][0]
    profile = baseline.profile_for(moved)
    from_new = [
        item
        for item in small.events
        if item.user_id == moved
        and item.timestamp >= day
        and not profile.is_known_ip(item.ip_address)
    ]
    assert len(from_new) >= ProfileLearningConfig().confirmations + 1
    addresses = Counter(item.ip_address for item in from_new)  # one address per moved user
    address = addresses.most_common(1)[0][0]
    from_new = [item for item in from_new if item.ip_address == address]

    def flags(published: list[dict]) -> list[int]:
        """Is the address new to the profile, per event, in the order they came."""
        records_by_id = {record["event"]["event_id"]: record for record in published}
        return [records_by_id[item.event_id]["features"]["is_new_ip"] for item in from_new]

    original = dict(baseline.profiles)
    plain, published = enrich_in_steps(small.events, baseline, None)
    assert flags(published) == [1] * len(from_new)  # nobody learns: it stays new

    learner, published = enrich_in_steps(
        small.events, baseline, ProfileLearningConfig(feedback_delay=timedelta(0))
    )
    learnt = flags(published)

    assert learner.learned > 0
    assert learnt == sorted(learnt, reverse=True)  # new, then known, and never new again
    assert learnt.index(0) >= ProfileLearningConfig().confirmations
    assert address in baseline.profile_for(moved).known_ips
    learner.restore()
    assert baseline.profiles == original


def test_the_profiles_and_the_weights_adapt_only_with_feedback(baseline, small_risk):
    producer = InProcessBroker().producer()

    with pytest.raises(ValueError, match="feedback"):
        EnricherService(Enricher(baseline), producer, learning=ProfileLearningConfig())
    with pytest.raises(ValueError, match="feedback"):
        ScorerService(
            RiskPipeline(baseline, small_risk, ml=SilentScorer()),
            producer,
            adaptation=AdaptationConfig(),
        )


def score_in_steps(events, baseline, small_risk, adaptation, feedback=None):
    """The dataset through the enricher, then through an adaptive scorer in batches of 500."""
    broker = InProcessBroker(clock=FakeClock())
    EnricherService(Enricher(baseline), broker.producer()).step(
        raw_topic(broker, [line_of(item) for item in events]), batch=len(events), timeout=0
    )
    service = ScorerService(
        RiskPipeline(baseline, small_risk, ml=SilentScorer()),
        broker.producer(),
        adaptation=adaptation,
        feedback=feedback if feedback is not None else FeedbackStore(events, timedelta(0)),
    )

    enriched = broker.consumer(ENRICHED)
    while service.step(enriched, batch=500, timeout=0):
        pass
    return service


def test_the_scorer_corrects_the_weights_with_the_verdicts_and_puts_them_back(
    small, baseline, small_risk
):
    initial = small_risk.weights
    service = score_in_steps(small.events, baseline, small_risk, AdaptationConfig())

    assert service.corrections > 0
    weights = service.weights
    assert weights != initial
    assert weights.context + weights.behavioural + weights.ml == pytest.approx(1.0)

    service.restore()
    assert service.weights == initial


def test_no_verdict_in_time_no_correction(small, baseline, small_risk):
    """The verdicts a year late never arrive: the weights stay as they were."""
    service = score_in_steps(
        small.events,
        baseline,
        small_risk,
        AdaptationConfig(feedback_delay=timedelta(days=365)),
    )

    assert service.corrections == 0
    assert service.weights == small_risk.weights


def test_a_verdict_on_an_event_the_scorer_never_scored_is_ignored(small, baseline, small_risk):
    service = score_in_steps(
        small.events,
        baseline,
        small_risk,
        AdaptationConfig(),
        feedback=FeedbackStore([*small.events, event(9999)], timedelta(0)),
    )

    assert service.corrections > 0


# --- the whole stream ------------------------------------------------------------


def test_the_stream_scores_what_the_batch_scores(lines, small, baseline, small_risk, tmp_path):
    path = tmp_path / "scored.jsonl"

    report = run_stream(lines, baseline, small_risk, JsonlSink(path))

    batch = score_lines(lines, Baseline.from_dict(small.baseline), small_risk)
    stored = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert report.sent == report.stored == len(batch.scored) == len(stored)
    assert [record["risk"]["score"] for record in stored] == pytest.approx(
        [item.risk.score for item in batch.scored],
        abs=1e-6,  # the wire rounds to six decimals
    )
    assert report.alerts == alert_counts(batch.scored)
    assert report.rejected == 0 and report.throughput > 0
    assert report.training == batch.training
    assert report.training["events"] > 0
    assert 0 <= report.p50 <= report.p95 <= report.p99


def test_a_trained_model_is_used_as_it_is(lines, small, baseline, small_risk):
    report = run_stream(lines, baseline, small_risk, CountingSink(), ml=SilentScorer())

    expected = RiskPipeline(Baseline.from_dict(small.baseline), small_risk, ml=SilentScorer())
    assert report.training == {}  # nothing to train: the model came from outside
    assert report.alerts == alert_counts(expected.process_batch(lines).scored)


def test_broken_records_are_rejected_and_counted(lines, baseline, small_risk):
    junk = ["not json", '{"event_id": "evt"}']
    events, broken = read_lines([*lines[:5], *junk, *lines[5:]])
    assert len(events) == len(lines) and broken == [junk.encode() for junk in junk]

    report = run_stream([*lines, *junk], baseline, small_risk, CountingSink())

    assert report.rejected == 2
    assert report.sent == len(lines) + 2 and report.stored == len(lines)


def test_an_empty_stream_ends_at_once(baseline, small_risk):
    report = run_stream([], baseline, small_risk, CountingSink())

    assert (report.sent, report.stored, report.rejected, report.throughput) == (0, 0, 0, 0.0)
    assert (report.p50, report.p95, report.p99) == (0.0, 0.0, 0.0)


def test_a_paced_replay_takes_the_time_of_the_dataset(lines, baseline, small_risk):
    seconds = 0.5  # a week of the dataset in half a second
    speed = 7 * 24 * 3600 / seconds

    report = run_stream(lines, baseline, small_risk, CountingSink(), speed=speed)

    assert seconds <= report.seconds < seconds + 10  # the pace sets the time; the services keep up
    assert report.stored == len(lines)


class ExplodingSink:
    def write(self, records) -> None:
        raise RuntimeError("the storage is down")

    def close(self) -> None:
        return None


def test_a_failing_storage_stops_the_stream_instead_of_hanging(lines, baseline, small_risk):
    outcome: dict[str, str] = {}

    def run() -> None:
        try:
            run_stream(lines, baseline, small_risk, ExplodingSink())
        except RuntimeError as error:  # re-raised in the calling thread once every thread is done
            outcome["error"] = str(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=20)

    assert not thread.is_alive()
    assert outcome == {"error": "the storage is down"}


def test_the_adaptive_stream_takes_the_same_path_whatever_the_pace(lines, small, small_risk):
    """The batches are waited for, so the pace of the replay leaves the model the same."""
    adaptive = {"adaptation": AdaptationConfig(step="errors"), "learning": ProfileLearningConfig()}
    baseline = Baseline.from_dict(small.baseline)
    original = dict(baseline.profiles)

    first = run_stream(lines, baseline, small_risk, CountingSink(), **adaptive)
    paced = run_stream(
        lines, baseline, small_risk, CountingSink(), speed=7 * 24 * 3600 / 0.5, **adaptive
    )  # the week in half a second
    again = run_stream(lines, baseline, small_risk, CountingSink(), **adaptive)

    assert first.corrections > 0 and first.learned > 0
    assert first.weights_at_end is not None and first.weights_at_end != small_risk.weights
    path = (first.alerts, first.corrections, first.learned, first.weights_at_end)
    for other in (paced, again):
        assert (other.alerts, other.corrections, other.learned, other.weights_at_end) == path
    assert baseline.profiles == original  # left as it was found, as were the weights


def test_a_run_tells_every_correction_of_the_weights(lines, small, small_risk):
    sink = MemorySink()
    report = run_stream(
        lines,
        Baseline.from_dict(small.baseline),
        small_risk,
        sink,
        adaptation=AdaptationConfig(step="errors"),
    )

    assert sink.written == report.stored == len(sink.records) == len(lines)
    assert [record["event"]["event_id"] for record in sink.records] == [
        json.loads(line)["event_id"] for line in lines
    ]  # stored in the order they came
    assert len(report.weight_history) == report.corrections > 0
    assert report.weight_history[-1].weights == report.weights_at_end
    moments = [update.at for update in report.weight_history]
    assert moments == sorted(moments)


def test_a_stored_record_comes_back_with_its_ground_truth(small, baseline, small_risk):
    items = (
        RiskPipeline(baseline, small_risk, ml=SilentScorer())
        .process_batch([line_of(event) for event in small.events[:40]])
        .scored
    )
    item = next(item for item in items if item.risk.factors)

    back = ScoredEvent.from_record(item.to_dict(), item.event)

    assert back.event is item.event  # the label and the scenario come from the dataset
    assert back.features.to_dict() == item.features.to_dict()
    assert back.risk.score == pytest.approx(item.risk.score, abs=1e-6)  # the wire rounds
    assert [factor.name for factor in back.risk.factors] == [
        factor.name for factor in item.risk.factors
    ]
    with pytest.raises(ValueError, match="does not belong"):
        ScoredEvent.from_record(item.to_dict(), small.events[-1])


# --- the command -----------------------------------------------------------------


def test_stream_command_plays_the_dataset_and_can_store_the_result(small_configs, tmp_path, capsys):
    directory = tmp_path / "data"
    assert (
        main(["generate", "--config", str(small_configs["generator"]), "--out", str(directory)])
        == 0
    )
    scored = tmp_path / "scored.jsonl"

    exit_code = main(
        [
            "stream",
            "--data",
            str(directory / "dataset.jsonl"),
            "--baseline",
            str(directory / "baseline.json"),
            "--config",
            str(small_configs["risk"]),
            "--out",
            str(scored),
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "events through the stream in" in out and "events per second" in out
    assert "Latency from sending to storing: p50" in out
    assert "ML model trained on" in out
    assert "Alerts by label:" in out
    sent = (directory / "dataset.jsonl").read_text(encoding="utf-8").count("\n")
    assert scored.read_text(encoding="utf-8").count("\n") == sent


def test_the_stream_command_lets_the_model_adapt(small_configs, tmp_path, capsys):
    directory = tmp_path / "data"
    assert (
        main(["generate", "--config", str(small_configs["generator"]), "--out", str(directory)])
        == 0
    )

    exit_code = main(
        [
            "stream",
            "--data",
            str(directory / "dataset.jsonl"),
            "--baseline",
            str(directory / "baseline.json"),
            "--config",
            str(small_configs["risk"]),
            "--out",
            str(tmp_path / "scored.jsonl"),
            "--adapt",
            "errors",
            "--learn",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Weights: (0.40, 0.35, 0.25) -> (" in out
    assert "corrections by the feedback" in out
    assert "Profiles: " in out and "updates by the confirmed ordinary events" in out


def test_stream_command_explains_a_missing_file(tmp_path, capsys):
    exit_code = main(["stream", "--data", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path)])

    assert exit_code == 2
    assert "File not found" in capsys.readouterr().err
