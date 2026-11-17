"""Sessions outside the study database (A-20) and WAL-safe, scheduled backups.

Runs without torch/tensorflow:  python -m pytest --noconftest tests/platform/test_sessions_and_backup.py
"""

import gzip
import sqlite3

import pytest
from flask import Flask, session
from flask_session import Session
from flask_sqlalchemy import SQLAlchemy

from server.platform.eventlog import scheduler
from server.platform.eventlog.sqlite import install_sqlite_pragmas
from server.platform.persistence.sessions import configure_sessions
from server.scripts import backup_db


def _session_app(tmp_path, refresh=False):
    install_sqlite_pragmas()
    app = Flask("sess%s" % refresh)
    study_url = "sqlite:///%s" % (tmp_path / "study.sqlite")
    app.config.update(SQLALCHEMY_DATABASE_URI=study_url, SECRET_KEY="k", TESTING=True)
    # a private SQLAlchemy object per app: Flask-Session defines its table on db.Model
    local_db = SQLAlchemy()
    session_url = configure_sessions(app, local_db, study_url)
    app.config["SESSION_REFRESH_EACH_REQUEST"] = refresh
    local_db.init_app(app)
    sess = Session()
    sess.init_app(app)
    app.local_db = local_db
    return app, session_url


def test_sessions_live_in_their_own_database(tmp_path):
    app, session_url = _session_app(tmp_path)
    assert session_url.endswith("sessions.sqlite")

    @app.get("/set")
    def set_():
        session["x"] = 1
        return "ok"

    with app.app_context():
        app.local_db.create_all()
        app.test_client().get("/set")
    study = sqlite3.connect(str(tmp_path / "study.sqlite"))
    sessions = sqlite3.connect(str(tmp_path / "sessions.sqlite"))
    names = lambda con: {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    assert "sessions" not in names(study)
    assert "sessions" in names(sessions)
    assert sessions.execute("select count(*) from sessions").fetchone()[0] == 1


@pytest.mark.parametrize("refresh, expected", [(False, 2), (True, 1)])
def test_a20_read_only_request_does_not_overwrite_concurrent_change(tmp_path, refresh, expected):
    """A slow read-only request (e.g. event ingestion) must not undo a concurrent update.

    With the old setting (refresh on every request) the slow request writes its stale copy
    back and the change is lost (expected == 1: the bug); with the fix it survives.
    """
    app, _ = _session_app(tmp_path, refresh=refresh)
    holder = {}

    @app.get("/set")
    def set_():
        session["x"] = 1
        return "ok"

    @app.get("/slow-read")
    def slow_read():
        seen = session.get("x")  # session loaded at request start
        holder["other"].get("/bump")  # a concurrent request changes it meanwhile
        return str(seen)

    @app.get("/bump")
    def bump():
        session["x"] = 2
        return "ok"

    @app.get("/get")
    def get():
        return str(session.get("x"))

    with app.app_context():
        app.local_db.create_all()
    c1 = app.test_client()
    c1.get("/set")
    c2 = app.test_client()
    cookie = c1.get_cookie("session") or c1.get_cookie(app.config["SESSION_COOKIE_NAME"])
    c2.set_cookie(cookie.key, cookie.value)
    holder["other"] = c2
    c1.get("/slow-read")
    assert c1.get("/get").get_data(as_text=True) == str(expected)


def test_sqlite_backup_includes_data_still_in_the_wal(tmp_path):
    db_file = tmp_path / "live.sqlite"
    con = sqlite3.connect(str(db_file))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("create table t (v integer)")
    con.execute("insert into t values (42)")
    con.commit()  # committed, but the main file may not hold it yet
    assert (tmp_path / "live.sqlite-wal").exists()
    dest = tmp_path / "db_test.sqlite.gz"
    backup_db._copy_sqlite("sqlite:///%s" % db_file, dest)
    restored = tmp_path / "restored.sqlite"
    restored.write_bytes(gzip.open(dest).read())
    assert sqlite3.connect(str(restored)).execute("select v from t").fetchall() == [(42,)]
    con.close()


def test_scheduled_backup_only_when_due(tmp_path, monkeypatch):
    db_file = tmp_path / "live.sqlite"
    sqlite3.connect(str(db_file)).executescript("create table t(v); insert into t values (1);")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///%s" % db_file)
    monkeypatch.setenv("BACKUP_DIR", str(tmp_path / "backups"))
    first = scheduler.backup_if_due(interval_s=3600)
    assert first is not None and first.exists()
    assert scheduler.backup_if_due(interval_s=3600) is None  # newest is fresh
    assert scheduler.backup_if_due(interval_s=0) is not None  # due again
    assert scheduler.start(interval_minutes=0) is False  # off by default
