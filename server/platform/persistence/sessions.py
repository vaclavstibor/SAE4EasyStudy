"""Flask-Session configuration that keeps sessions out of the study database.

Server-side sessions are rewritten constantly. Kept in the study database, every page
view competes with the event writers for the same write lock (SQLite) or the same
connections, and a slow request can overwrite the session a concurrent request just
changed (issue A-20). So:

* sessions live in their own database (``SESSION_DATABASE_URL``, default: a separate
  SQLite file next to the study database) via a Flask-SQLAlchemy bind;
* a session is written back only when the request changed it
  (``SESSION_REFRESH_EACH_REQUEST = False``); read-only requests such as event ingestion
  can therefore never clobber a concurrent change.

The study tables never depend on session content: events carry their own ids.
"""

import logging
import os
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError

SESSION_BIND_KEY = "sessions"


def resolve_session_database_url(study_db_url: str) -> str:
    explicit = os.environ.get("SESSION_DATABASE_URL", "").strip()
    if explicit:
        if explicit.startswith("postgres://"):
            explicit = explicit.replace("postgres://", "postgresql://", 1)
        return explicit
    if study_db_url.startswith("sqlite:///") and not study_db_url.endswith(":memory:"):
        path = Path(study_db_url[len("sqlite:///"):])
        return "sqlite:///%s" % (path.parent / "sessions.sqlite")
    if study_db_url.startswith("sqlite"):  # in-memory study database
        return "sqlite://"
    from server.platform.persistence.db import DEFAULT_INSTANCE_PATH

    Path(DEFAULT_INSTANCE_PATH).mkdir(parents=True, exist_ok=True)
    return "sqlite:///%s" % (Path(DEFAULT_INSTANCE_PATH) / "sessions.sqlite")


def configure_sessions(app, db, study_db_url: str) -> str:
    """Set the config keys Flask-Session reads; returns the session database URL."""
    url = resolve_session_database_url(study_db_url)
    binds = dict(app.config.get("SQLALCHEMY_BINDS") or {})
    binds[SESSION_BIND_KEY] = url
    app.config["SQLALCHEMY_BINDS"] = binds
    app.config["SESSION_TYPE"] = "sqlalchemy"
    app.config["SESSION_SQLALCHEMY"] = db
    app.config["SESSION_SQLALCHEMY_BIND_KEY"] = SESSION_BIND_KEY
    app.config["SESSION_REFRESH_EACH_REQUEST"] = False
    app.config["SESSION_SQLALCHEMY_TABLE"] = os.environ.get("SESSION_TABLE_NAME") or "sessions"
    return url


SESSION_BUSY_TIMEOUT_MS = 2000
LOG = logging.getLogger("sessions")


def limit_session_lock_wait(app, db, timeout_ms: int = None) -> None:
    """Make a locked sessions database fail within ``timeout_ms`` (default 2 s).

    Every request writes the session once, and Flask-Session retries failed reads, so a
    lock held by another process (a stale worker) would otherwise cost
    attempts x 10 s of the study database's busy_timeout per request.
    """
    if not app.config["SQLALCHEMY_BINDS"][SESSION_BIND_KEY].startswith("sqlite"):
        return
    timeout_ms = int(timeout_ms or os.environ.get("SESSION_BUSY_TIMEOUT_MS") or SESSION_BUSY_TIMEOUT_MS)
    with app.app_context():
        engine = db.engines[SESSION_BIND_KEY]

        @event.listens_for(engine, "connect")  # runs after the global pragma hook
        def _short_busy_timeout(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA busy_timeout=%d" % timeout_ms)
            finally:
                cursor.close()


def guard_session_saves(app, db) -> None:
    """Answer a failed session write once, with HTTP 503 and a log line.

    Without this the exception leaves ``save_session``, Flask handles it as a 500, and
    finalizing that 500 saves the session again: one lock costs several busy_timeouts.
    """
    interface = app.session_interface
    original = interface.save_session

    def save_session(app_, session, response):
        try:
            return original(app_, session, response)
        except SQLAlchemyError as exc:
            LOG.error("session could not be saved (sessions database locked?): %s", exc)
            try:
                db.session.rollback()
            except Exception:  # pragma: no cover
                pass
            response.set_data(b"Session storage unavailable, please retry.")
            response.status_code = 503
            response.headers.pop("Location", None)
            response.headers["Retry-After"] = "5"

    interface.save_session = save_session
