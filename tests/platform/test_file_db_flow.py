"""File-database flow and stale-lock tests (the 2026-11-17 hang).

The study and the sessions live in two SQLite files, WAL on, busy_timeout lowered to
500 ms so that a lock shows up as an error instead of a long wait. Flask's in-process
test client only: no server, no port. Needs no torch (the text modality is stubbed)::

    python -m pytest --noconftest tests/platform/test_file_db_flow.py
"""

import json
import os
import sqlite3
import sys
import threading
import time
import types

import pytest

try:  # the plugin imports imdb at load time; a test does not need it
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    _m = types.ModuleType("imdb")
    _m.Cinemagoer = object
    sys.modules["imdb"] = _m

from tests.plugins.steering.test_steering_actions_and_security import (  # noqa: E402
    _seed,
    _stub_text_modality,
)

LOCK_WAIT_S = 0.5


def _pooled_connections(app):
    from server.platform.persistence.db import db

    with app.app_context():
        return {n: e.pool.checkedin() + e.pool.checkedout() for n, e in db.engines.items()}


@pytest.fixture(scope="module")
def _built_app(tmp_path_factory):
    # create_app defines the Flask-Session table on the shared metadata: once per process
    tmp = tmp_path_factory.mktemp("filedb")
    from server.platform.eventlog import sqlite as sqlite_settings

    saved = {k: os.environ.get(k) for k in _ENV}
    sqlite_settings.BUSY_TIMEOUT_MS = int(LOCK_WAIT_S * 1000)
    os.environ["DATABASE_URL"] = "sqlite:///%s" % (tmp / "study.sqlite")
    os.environ["SESSION_DATABASE_URL"] = "sqlite:///%s" % (tmp / "sessions.sqlite")
    os.environ["EVENT_OUTBOX_PATH"] = str(tmp / "outbox" / "events.jsonl")
    os.environ["APP_SECRET_KEY"] = "test-secret"
    # the conftest app may exist already: its Flask-Session table name is taken
    os.environ["SESSION_TABLE_NAME"] = "sessions_filedb"
    os.environ["SESSION_BUSY_TIMEOUT_MS"] = str(int(LOCK_WAIT_S * 1000))
    from server.platform.app import create_app
    app = create_app()
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["TESTING"] = True
    app.pooled_after_create = _pooled_connections(app)
    yield app, tmp
    sqlite_settings.BUSY_TIMEOUT_MS = 10000
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


_ENV = ("SESSION_TABLE_NAME", "SESSION_BUSY_TIMEOUT_MS", "DATABASE_URL", "SESSION_DATABASE_URL", "EVENT_OUTBOX_PATH", "APP_SECRET_KEY")


@pytest.fixture()
def file_app(_built_app, monkeypatch):
    from server.platform.persistence.db import db

    # /eventlog/ingest checks the token itself, whatever WTF_CSRF_ENABLED says
    monkeypatch.setattr("server.platform.eventlog.routes.validate_csrf", lambda token: None)

    app, tmp = _built_app
    with app.app_context():
        db.session.remove()
        db.drop_all()
        db.create_all()
    from server.platform.eventlog import schema

    schema.register("flow-test-ping", [], description="test", source="client", allow_extra=True)
    yield app, db, tmp
    schema.unregister("flow-test-ping")
    with app.app_context():
        db.session.remove()


def _participant_client(app, db):
    with app.app_context():
        _, study, participation = _seed(db)
        ids = (participation.id, study.id, study.guid)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["participation_id"], sess["user_study_id"], sess["user_study_guid"] = ids
        sess["approach_order"] = [0, 1]
        sess["current_phase"] = 0
        sess["iteration"] = 1
    return client


def _ingest(client, n, tag):
    events = [
        {
            "event_id": "%s-%d" % (tag, i),
            "type": "flow-test-ping",
            "payload": {"page": "x"},
            "client_ts": "2026-11-17T10:00:00Z",
            "client_seq": i,
        }
        for i in range(n)
    ]
    return client.post(
        "/eventlog/ingest", data=json.dumps({"events": events}), content_type="application/json"
    )


def test_no_sqlite_connection_is_pooled_before_the_fork(file_app):
    """gunicorn --preload runs create_app in the master and forks the worker afterwards.
    A pooled SQLite connection would be shared with the worker (same file descriptors,
    same WAL index), which hangs on the first request that touches it."""
    app, _, _ = file_app
    assert set(app.pooled_after_create.values()) == {0}, app.pooled_after_create


def test_flow_on_file_databases_never_waits_on_its_own_lock(file_app, monkeypatch):
    app, db, _ = file_app
    from server.plugins.steering.service import audit

    client = _participant_client(app, db)
    _stub_text_modality(monkeypatch, adjustments={"cluster_99": 0.5}, features=[])

    def fake_adjust(data):  # what apply_feature_adjustment_iteration does to the databases
        from flask import session

        from server.plugins.steering.service.audit import transactional

        @transactional
        def write():
            class _R:
                adjustments = {"cluster_99": 0.5}
                features = []
                metadata = {}

            audit.record_text_steering(
                "adjust", _R, participation_id=session["participation_id"], approach_index=0,
                active_model={"steering_mode": "text"}, iteration=1,
            )

        write()
        session["iteration"] = session.get("iteration", 1) + 1
        return {"status": "ok", "recommendations": []}

    monkeypatch.setattr(
        "server.plugins.steering.routes.steering.actions.apply_feature_adjustment_iteration",
        fake_adjust,
    )
    start = time.time()
    for i in range(4):
        r = client.post(
            "/sae_steering/parse-text-steering",
            data=json.dumps({"query": "dark fantasy %d" % i}),
            content_type="application/json",
        )
        assert r.status_code == 200, r.get_data(as_text=True)
        r = client.post(
            "/sae_steering/adjust-features", data=json.dumps({}), content_type="application/json"
        )
        assert r.status_code == 200 and r.get_json()["status"] == "ok", r.get_data(as_text=True)
        r = _ingest(client, 5, "b%d" % i)
        assert r.status_code == 200, r.get_data(as_text=True)
        assert r.get_json()["inserted"] == 5
    assert time.time() - start < 5 * LOCK_WAIT_S * 4  # no request waited out a lock


def test_stale_lock_on_sessions_fails_fast_and_visibly(file_app, caplog, monkeypatch):
    """Another process holds BEGIN IMMEDIATE on sessions.sqlite (hypothesis A): the request
    must give an HTTP error within about the busy_timeout, not hang."""
    app, db, tmp = file_app
    client = _participant_client(app, db)
    _stub_text_modality(monkeypatch, adjustments={"cluster_99": 0.5}, features=[])
    holder = sqlite3.connect(str(tmp / "sessions.sqlite"), timeout=0.1, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    app.config["PROPAGATE_EXCEPTIONS"] = False
    app.testing = False
    timings, codes = [], []
    try:
        with caplog.at_level("ERROR"):
            for _ in range(2):  # a new session is written back: that needs the write lock
                start = time.time()
                r = client.post(  # changes the session, so it must be written back
                    "/sae_steering/parse-text-steering",
                    data=json.dumps({"query": "dark fantasy"}),
                    content_type="application/json",
                )
                timings.append(time.time() - start)
                codes.append(r.status_code)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    # an error within a few busy_timeouts: one request really costs about 6 x LOCK_WAIT_S (3 s), so the old bound
    # (6 x, 3.0 s) had no margin and failed under load; 16 x (8 s) still fails on a hang (a hang never returns)
    assert max(timings) < 16 * LOCK_WAIT_S, timings
    assert 503 in codes, (codes, timings)
    assert "session could not be saved" in caplog.text
    # and once the lock is gone the app serves again
    assert client.get("/login").status_code == 200


def test_stale_lock_on_study_db_ingest_goes_to_outbox_in_time(file_app):
    app, db, tmp = file_app
    client = _participant_client(app, db)
    holder = sqlite3.connect(str(tmp / "study.sqlite"), timeout=0.1, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        start = time.time()
        r = _ingest(client, 3, "locked")
        elapsed = time.time() - start
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert elapsed < 10 * LOCK_WAIT_S, elapsed
    assert r.status_code == 200
    assert r.get_json()["queued"] == 3  # kept in the outbox, replayed later
    assert _ingest(client, 3, "locked").get_json()["queued"] == 0


def test_concurrent_threads_do_not_deadlock(file_app):
    """gthread workers serve several requests at once: they must finish, not wait forever."""
    app, db, _ = file_app
    clients = [_participant_client(app, db) for _ in range(1)]
    results = []

    def worker(i):
        c = app.test_client()
        with c.session_transaction() as sess:
            with clients[0].session_transaction() as other:
                sess.update(dict(other))
        results.append(_ingest(c, 5, "t%d" % i).status_code)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert not any(t.is_alive() for t in threads)
    assert sorted(results) == [200] * 4


@pytest.mark.parametrize("script", ["scripts/run-dev.sh", "server/docker-entrypoint.sh"])
def test_gunicorn_serves_with_threads_and_a_finite_timeout(script):
    """A sync worker with --timeout 0 blocks on any idle connection (browser pre-connect,
    port forward) and then serves nobody."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / script).read_text()
    assert "-k gthread" in text
    assert "GUNICORN_TIMEOUT:-0}" not in text


def test_the_deployed_server_keeps_an_idle_connection_longer_than_a_proxy_does():
    """gunicorn's default keep-alive of 2 s against a proxy that reuses its connection: a POST sent in the instant
    of the close is answered 502 (rehearsal on the server, 2026-12-28)."""
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "server/docker-entrypoint.sh").read_text()
    start = text[text.index("exec python -m gunicorn"):]
    found = re.search(r'--keep-alive "\$\{GUNICORN_KEEPALIVE:-(\d+)\}" \\\n', start)
    assert found and int(found.group(1)) >= 120
