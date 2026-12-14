"""Flask application factory and platform composition root.

Wires together the platform blueprints (auth, admin, participant flow), loads the
canonical study plugins, and configures persistence, sessions, and CSRF protection.
"""

import os
import random
import secrets
import time
from importlib import import_module
from pathlib import Path

import flask
import numpy as np
from flask_login import LoginManager

from server.platform.admin import main as main_blueprint
from server.platform.auth import auth as auth_blueprint
from server.platform.participant_flow import bp as participant_flow_blueprint
from server.platform.participant_flow import emit_assets
from server.platform.eventlog import models as _eventlog_models  # noqa: F401  (tables for create_all)
from server.platform.eventlog import routes as eventlog_routes
from server.platform.eventlog.sqlite import install_sqlite_pragmas
from server.platform.persistence.base_models import User
from server.platform.persistence.db import DEFAULT_INSTANCE_PATH, csrf, db, resolve_database_url, sess
from server.platform.persistence.sessions import configure_sessions, guard_session_saves, limit_session_lock_wait
from server.platform.runtime.plugin_registry import load_canonical_plugin_contracts

try:
    import tensorflow as tf
except Exception:
    tf = None


PLATFORM_ROOT = Path(__file__).resolve().parent
SERVER_ROOT = PLATFORM_ROOT.parent


install_sqlite_pragmas()  # foreign keys, WAL and busy_timeout on SQLite


def release_connections_before_fork(app: flask.Flask) -> None:
    """Close every pooled database connection of ``app``.

    ``gunicorn --preload`` calls ``create_app`` in the master and forks the workers
    afterwards. A SQLite connection left in the pool would be inherited by the worker:
    both processes then share its file descriptors and the mmap-ed WAL index, and the
    worker's first request that touches the file can block (2026-11-17). Connections are
    reopened lazily, per process, on first use.
    """
    with app.app_context():
        db.session.remove()
        for engine in db.engines.values():
            engine.dispose()


#: what the env examples (deployment/app.env.example, docker/compose.env.example) put in APP_SECRET_KEY, and the
#: placeholder that qa/RAILWAY_PREVIEW.md showed until 2026-12-14: a text printed in the repository is never a key
SECRET_KEY_PLACEHOLDERS = {"", "change-me", "PASTE_A_RANDOM_STRING_HERE"}


def resolve_secret_key(instance_path: Path = DEFAULT_INSTANCE_PATH) -> str:
    """``APP_SECRET_KEY``, or else a random key made once and kept in ``<instance>/secret_key`` (git-ignored).

    The key signs the login's remember cookie and the CSRF tokens: a key written in the repository (the fallback
    until 2026-11-28) would let anyone forge a researcher's login. A placeholder from the env examples counts as
    unset. The file survives restarts (the instance folder is the persistent volume of a deployment).
    """
    explicit = os.environ.get("APP_SECRET_KEY", "").strip()
    if explicit not in SECRET_KEY_PLACEHOLDERS:
        return explicit
    path = Path(instance_path) / "secret_key"
    try:
        kept = path.read_text(encoding="utf-8").strip()
        if kept:
            return kept
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(32)
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:  # another process made it first
        return path.read_text(encoding="utf-8").strip()
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(key)
    print(f"[startup] APP_SECRET_KEY not set: made a random key in {path}", flush=True)
    return key


def create_app() -> flask.Flask:
    """Build and return the configured Flask application.

    Returns:
        The application instance with all blueprints, persistence, and plugin
        contracts registered.
    """
    app = flask.Flask(
        "server",
        template_folder=str(PLATFORM_ROOT / "web" / "templates"),
        static_folder=str(SERVER_ROOT / "static"),
    )

    @app.get("/healthz")
    def healthz():
        return "ok", 200

    app.config["SECRET_KEY"] = resolve_secret_key()
    app.config["STUDY_AUTHOR_NAME"] = os.environ.get(
        "STUDY_AUTHOR_NAME", "Václav Stibor"
    )
    app.config["STUDY_AUTHOR_CONTACT"] = os.environ.get(
        "STUDY_AUTHOR_CONTACT", "vaclav.stibor647@student.cuni.cz"
    )

    @app.context_processor
    def inject_study_author_info():
        return {
            "study_author_name": app.config["STUDY_AUTHOR_NAME"],
            "study_author_contact": app.config["STUDY_AUTHOR_CONTACT"],
        }

    db_url = resolve_database_url()
    app.config["SQLALCHEMY_DATABASE_URI"] = db_url

    backend = (
        "postgres"
        if db_url.startswith("postgresql")
        else ("sqlite" if db_url.startswith("sqlite") else db_url.split(":", 1)[0])
    )
    print(f"[startup] SQLAlchemy backend: {backend}", flush=True)
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
        "pool_pre_ping": True,
        "pool_recycle": 1800,
    }
    app.config["SESSION_COOKIE_NAME"] = os.environ.get("SESSION_COOKIE_NAME", "something")
    session_db_url = configure_sessions(app, db, db_url)  # own database, see sessions.py
    print(f"[startup] sessions database: {session_db_url.split(':', 1)[0]}", flush=True)

    db.init_app(app)
    sess.init_app(app)
    limit_session_lock_wait(app, db)
    guard_session_saves(app, db)
    csrf.init_app(app)

    login_manager = LoginManager(app)
    app.jinja_env.globals["emit_assets"] = emit_assets

    @login_manager.user_loader
    def user_loader(user_id):
        return User.query.get(user_id)

    app.register_blueprint(main_blueprint)
    app.register_blueprint(auth_blueprint)
    app.register_blueprint(participant_flow_blueprint)

    plugin_contracts = load_canonical_plugin_contracts()
    app.extensions["study_plugin_contracts"] = plugin_contracts
    for plugin in plugin_contracts:
        app.register_blueprint(plugin.blueprint)
        # Eagerly import the plugin's models module (declared via persistence_hooks)
        # so SQLAlchemy sees its tables before db.create_all(). Keeps the platform
        # free of hard-coded references to specific plugin packages.
        models_module = plugin.persistence_hooks.get("models_module")
        if models_module:
            import_module(models_module)

    with app.app_context():
        db.create_all()

    eventlog_routes.init_app(app)  # /eventlog/ingest, the browser script, outbox replay

    release_connections_before_fork(app)

    time_int = int(time.time())
    seed = os.getpid() + time_int
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)
    print(f"Seeding with: {seed} ({time_int}, {os.getpid()})", flush=True)

    return app
