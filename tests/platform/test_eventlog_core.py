"""Event log core: schema validation, idempotent retries, outbox replay, concurrency.

Runs without torch/tensorflow:  python -m pytest --noconftest tests/platform/test_eventlog_core.py
"""

import json
import threading

import pytest
from sqlalchemy.exc import OperationalError

from server.platform.eventlog import (
    EventValidationError,
    F,
    build_envelope,
    ingest,
    ingest_or_outbox,
    outbox,
    schema,
    register,
    replay_outbox,
    stage,
    transaction,
)
from server.platform.eventlog.models import StudyEvent
from server.platform.persistence.db import db
from tests._minimal_app import add_participation, make_app

@pytest.fixture(autouse=True)
def _test_types():
    """Throw-away event types; removed afterwards so they do not leak into the dictionary."""
    register(
        "t.demo",
        [F("n", "int"), F("note", "str", required=False, free_text=True)],
        description="test event",
        source="both",
    )
    register("t.server", [F("x", "num")], description="server only test event", source="server")
    yield
    schema.unregister("t.demo")
    schema.unregister("t.server")


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path)
    with app.app_context():
        yield app
        db.session.remove()


def _env(pid, n=1, **kw):
    return build_envelope("t.demo", {"n": n}, participation_id=pid, **kw)


def count(pid=None):
    q = StudyEvent.query
    if pid:
        q = q.filter_by(participation_id=pid)
    return q.count()


def test_validation_is_loud(app, caplog):
    """Client events are rejected; the app's own events never break an action: they are kept with
    ``_schema_problems`` and logged as errors. Unknown types, wrong source and oversize still raise."""
    pid = add_participation()
    for bad in ({}, {"n": "x"}, {"n": True}, {"n": 1, "zzz": 1}):
        with pytest.raises(EventValidationError):
            build_envelope("t.demo", dict(bad), participation_id=pid, source="client")
    with caplog.at_level("ERROR", logger="eventlog"):
        for bad in ({}, {"n": "x"}, {"n": True}, {"n": 1, "zzz": 1}):
            env = build_envelope("t.demo", dict(bad), participation_id=pid)
            assert env["payload"]["_schema_problems"], bad
    assert sum("schema drift" in r.getMessage() for r in caplog.records) == 4
    with pytest.raises(EventValidationError):
        build_envelope("nope", {}, participation_id=pid)  # unknown type
    with pytest.raises(EventValidationError):
        build_envelope("t.server", {"x": 1}, participation_id=pid, source="client")
    with pytest.raises(EventValidationError):
        from server.platform.eventlog.schema import MAX_PAYLOAD_BYTES

        build_envelope("t.demo", {"n": 1, "note": "x" * (MAX_PAYLOAD_BYTES + 10)}, participation_id=pid)
    assert count() == 0


def test_nan_becomes_null_and_then_fails_the_required_check(app):
    pid = add_participation()
    env = build_envelope("t.server", {"x": float("nan")}, participation_id=pid)
    assert env["payload"]["x"] is None and env["payload"]["_schema_problems"]


def test_transaction_commits_events_in_order_with_seq(app):
    pid = add_participation()
    with transaction() as tx:
        stage(_env(pid, 1))
        stage(_env(pid, 2))
    assert tx.committed
    rows = StudyEvent.query.order_by(StudyEvent.seq).all()
    assert [r.seq for r in rows] == [1, 2]
    assert [r.payload["n"] for r in rows] == [1, 2]
    assert rows[0].schema_version == 1 and rows[0].source == "server"


def test_rollback_loses_neither_state_nor_event(app):
    """The state change and its event commit together or both roll back."""
    pid = add_participation()
    with pytest.raises(RuntimeError):
        with transaction():
            stage(_env(pid, 1))
            raise RuntimeError("boom")
    assert count() == 0
    assert outbox.backlog() == 0  # a programming error is not a DB outage


def test_idempotent_retry_same_event_id_twice_one_row(app):
    pid = add_participation()
    env = _env(pid, 7, event_id="abc-123", source="client")
    assert ingest([env]) == ["inserted"]
    assert ingest([env]) == ["duplicate"]
    assert ingest([env, env]) == ["duplicate", "duplicate"]
    assert count() == 1
    with transaction():  # staging the same id again is also a no-op
        stage(env)
    assert count() == 1


def test_same_event_id_in_two_participations_is_two_rows(app):
    p1, p2 = add_participation("a"), add_participation("b")
    ingest([_env(p1, event_id="same"), _env(p2, event_id="same")])
    assert count() == 2


def test_unknown_participation_rejected(app):
    with pytest.raises(EventValidationError):
        ingest([_env(999)])


def _fail_commit_once(monkeypatch):
    from sqlalchemy.orm import Session

    real = Session.commit
    state = {"left": 1}

    def commit(self):
        if state["left"]:
            state["left"] -= 1
            raise OperationalError("COMMIT", {}, Exception("database is locked"))
        return real(self)

    monkeypatch.setattr(Session, "commit", commit)
    return state


def test_fault_injection_db_error_goes_to_outbox_and_replay_restores(app, monkeypatch):
    pid = add_participation()
    state = _fail_commit_once(monkeypatch)
    with transaction() as tx:
        stage(_env(pid, 1, event_id="e1"))
        stage(_env(pid, 2, event_id="e2"))
    assert not tx.committed
    assert count() == 0  # rolled back
    assert outbox.backlog() == 2  # nothing lost
    assert outbox.count_errors(__import__("datetime").datetime(2000, 1, 1)) == 1
    lines = [json.loads(l) for l in open(outbox.default_path())]
    assert [l["event_id"] for l in lines] == ["e1", "e2"]
    # the database is healthy again: replay restores both, flagged as replayed
    stats = replay_outbox()
    assert stats["inserted"] == 2 and stats["kept"] == 0
    assert count() == 2 and outbox.backlog() == 0
    assert all(r.replayed for r in StudyEvent.query.all())
    # replaying again (or a crash that left the line behind) cannot duplicate
    outbox.append(lines)
    assert replay_outbox()["duplicate"] == 2
    assert count() == 2


def test_fault_at_insert_time_also_reaches_outbox(app, monkeypatch):
    pid = add_participation()
    from sqlalchemy import event as sa_event

    engine = db.engine
    armed = {"on": True}

    def boom(conn, cursor, statement, *a):
        if armed["on"] and statement.startswith("INSERT INTO study_event "):
            raise OperationalError(statement, {}, Exception("disk I/O error"))

    sa_event.listen(engine, "before_cursor_execute", boom)
    try:
        with transaction() as tx:
            stage(_env(pid, 1, event_id="x1"))
    finally:
        armed["on"] = False
        sa_event.remove(engine, "before_cursor_execute", boom)
    assert not tx.committed and count() == 0 and outbox.backlog() == 1
    assert replay_outbox()["inserted"] == 1


def test_ingest_or_outbox_queues_on_db_error(app, monkeypatch):
    pid = add_participation()
    _fail_commit_once(monkeypatch)
    res = ingest_or_outbox([_env(pid, 1, event_id="q1", source="client")])
    assert res["queued"] == 1 and count() == 0
    assert replay_outbox()["inserted"] == 1 and count() == 1


def test_outbox_unwritable_raises_loudly(app, monkeypatch):
    from server.platform.eventlog import EventWriteError

    pid = add_participation()
    _fail_commit_once(monkeypatch)
    monkeypatch.setattr(outbox, "append", lambda *a, **k: (_ for _ in ()).throw(OSError("ro")))
    with pytest.raises(EventWriteError):
        with transaction():
            stage(_env(pid, 1))


def test_invalid_outbox_line_is_rejected_not_retried_forever(app):
    pid = add_participation()
    bad = _env(pid, 1)
    bad["type"] = "no-such-type"  # can never be stored
    drift = _env(pid, 2, event_id="drift-2")
    drift["payload"] = {"n": "not an int"}  # the app's own event with schema drift: kept, annotated
    outbox.append([bad, drift])
    stats = replay_outbox()
    assert stats["rejected"] == 1 and outbox.backlog() == 0
    assert outbox.rejected_path().exists()
    kept = StudyEvent.query.filter_by(event_id="drift-2").one()
    assert kept.payload["_schema_problems"]


def test_concurrent_writers_unique_seq_no_loss(app, tmp_path):
    """Two writers (as two browser tabs / workers) append to one participation."""
    pid = add_participation()
    app_obj = app
    errors = []

    def writer(tag):
        try:
            with app_obj.app_context():
                for i in range(15):
                    with transaction() as tx:
                        stage(_env(pid, i, event_id="%s-%d" % (tag, i)))
                    assert tx.committed
                db.session.remove()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(t,)) for t in "ab"]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    seqs = sorted(r.seq for r in StudyEvent.query.filter_by(participation_id=pid))
    assert seqs == list(range(1, 31))  # gap-free and unique
    assert outbox.backlog() == 0


def test_concurrent_duplicate_ingest_one_row(app):
    pid = add_participation()
    env = _env(pid, 5, event_id="dup", source="client")
    results = []

    def go():
        with app.app_context():
            results.append(ingest([env])[0])
            db.session.remove()

    threads = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results).count("inserted") == 1
    assert count() == 1


def test_sqlite_wal_and_busy_timeout(app):
    mode = db.session.execute(db.text("PRAGMA journal_mode")).scalar()
    timeout = db.session.execute(db.text("PRAGMA busy_timeout")).scalar()
    assert mode == "wal" and int(timeout) >= 5000


def test_new_tables_compile_for_postgres_without_a_server():
    """Postgres must work too: the DDL of the new tables compiles for that dialect."""
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateIndex, CreateTable

    import server.plugins.steering.persistence.models  # noqa: F401  (SaeOrderSlot)

    for name in ("study_event", "study_event_counter", "study_completeness", "sae_order_slot"):
        table = db.metadata.tables[name]
        ddl = str(CreateTable(table).compile(dialect=postgresql.dialect()))
        assert "CREATE TABLE %s" % name in ddl
        assert "AUTOINCREMENT" not in ddl.upper() or name == "study_event"
        for index in table.indexes:
            str(CreateIndex(index).compile(dialect=postgresql.dialect()))
    ddl = str(CreateTable(db.metadata.tables["study_event"]).compile(dialect=postgresql.dialect()))
    assert "BIGSERIAL" in ddl and "uq_study_event_pid_eid" in ddl
