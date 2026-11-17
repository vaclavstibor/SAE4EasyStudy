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

import os
from pathlib import Path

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
    return url
