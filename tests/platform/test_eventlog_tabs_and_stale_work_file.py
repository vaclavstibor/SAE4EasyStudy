"""Event log: two tabs of one participant at the same time, and the work file of a replay that crashed.

Study data recording, acceptance test 2026-12-10. The behaviour of the event log is not changed here.
Runs without torch:  python -m pytest --noconftest tests/platform/test_eventlog_tabs_and_stale_work_file.py
"""

import json
import os
import threading
import time

import pytest

from server.platform.eventlog import F, build_envelope, ingest, outbox, register, replay_outbox, schema
from server.platform.eventlog.models import StudyEvent
from server.platform.persistence.db import db
from tests._minimal_app import add_participation, make_app


@pytest.fixture(autouse=True)
def _test_type():
    register("t.tab", [F("n", "int")], description="test event", source="both")
    yield
    schema.unregister("t.tab")


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path)
    with app.app_context():
        yield app
        db.session.remove()


def _env(pid, tab, i):
    return build_envelope("t.tab", {"n": i}, participation_id=pid, event_id="%s-%d" % (tab, i), source="client")


def test_two_tabs_of_one_participant_send_at_once_no_loss_no_duplicate_unique_seq(app):
    """A participant with two tabs open clicks in both at once, and one tab resends a batch: every event is stored once."""
    pid = add_participation()
    n = 25
    errors, results = [], {"a": [], "b": []}
    start = threading.Barrier(2)

    def tab(name):
        try:
            with app.app_context():
                batch = [_env(pid, name, i) for i in range(n)]
                start.wait(timeout=10)
                for k in range(0, n, 5):  # the queue of a tab goes out in batches of five
                    results[name] += ingest(batch[k:k + 5])
                results[name] += ingest(batch[:10])  # the tab did not see the answer and sends the first ten again
                db.session.remove()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=tab, args=(t,)) for t in "ab"]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    rows = StudyEvent.query.filter_by(participation_id=pid).all()
    ids = [r.event_id for r in rows]
    seqs = sorted(r.seq for r in rows)
    assert len(rows) == 2 * n and len(set(ids)) == 2 * n  # no loss, no duplicate
    assert set(ids) == {"%s-%d" % (t, i) for t in "ab" for i in range(n)}
    assert seqs == list(range(1, 2 * n + 1))  # sequence numbers unique and gap-free
    for name in "ab":  # the resent ten answered "duplicate"; the others "inserted"
        assert results[name].count("inserted") == n and results[name].count("duplicate") == 10
    assert outbox.backlog() == 0
    # within one tab the order of its own events is the order of its seq
    for name in "ab":
        own = [r.seq for r in sorted((r for r in rows if r.event_id.startswith(name)), key=lambda r: int(r.event_id[2:]))]
        assert own == sorted(own)


def _write_work_file(lines, age_s):
    work = outbox.default_path().with_name(outbox.default_path().name + ".replay.99999")
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    old = time.time() - age_s
    os.utime(str(work), (old, old))
    return work


def test_a_stale_work_file_of_a_crashed_replay_is_put_back_and_replayed(app):
    """The server died in the middle of a replay: at the next replay the events of the old work file reach the database."""
    pid = add_participation()
    envs = [_env(pid, "w", i) for i in range(3)]
    work = _write_work_file(envs, age_s=3600)  # older than the 600 s limit
    assert not outbox.default_path().exists() or outbox.backlog() == 0
    stats = replay_outbox()
    assert stats["inserted"] == 3 and stats["kept"] == 0 and stats["rejected"] == 0
    assert not work.exists() and outbox.backlog() == 0
    assert StudyEvent.query.filter_by(participation_id=pid).count() == 3
    assert all(r.replayed for r in StudyEvent.query.filter_by(participation_id=pid))


def test_a_stale_work_file_whose_events_are_already_stored_does_not_duplicate_them(app):
    """The crash came after some inserts: the replay of the old work file reports duplicates and stores nothing twice."""
    pid = add_participation()
    envs = [_env(pid, "w", i) for i in range(4)]
    ingest(envs[:2])  # two of the four were stored before the crash
    _write_work_file(envs, age_s=3600)
    stats = replay_outbox()
    assert stats["inserted"] == 2 and stats["duplicate"] == 2
    assert StudyEvent.query.filter_by(participation_id=pid).count() == 4


def test_a_fresh_work_file_is_left_alone(app):
    """A replay that is still running (work file younger than 600 s) is not touched by a second replay."""
    pid = add_participation()
    work = _write_work_file([_env(pid, "w", 0)], age_s=5)
    stats = replay_outbox()
    assert stats["inserted"] == 0 and work.exists()
    assert StudyEvent.query.filter_by(participation_id=pid).count() == 0
