"""Torch-free Flask app for persistence tests (no plugins, no model loading).

Used by the event-log tests; it runs wherever flask + flask-sqlalchemy are installed::

    python -m pytest --noconftest tests/platform/test_eventlog_core.py
"""

import datetime
import json
import os

from flask import Flask

from server.platform.eventlog import models as _eventlog_models  # noqa: F401
from server.platform.eventlog.sqlite import install_sqlite_pragmas
from server.platform.persistence.base_models import Participation, User, UserStudy
from server.platform.persistence.db import db


def make_app(tmp_path, name="test.sqlite", settings=None):
    install_sqlite_pragmas()
    os.environ["EVENT_OUTBOX_PATH"] = str(tmp_path / "outbox" / "events.jsonl")
    app = Flask("minimal")
    app.config.update(
        SQLALCHEMY_DATABASE_URI="sqlite:///%s" % (tmp_path / name),
        # when the full app was created in the same process, the global metadata also holds
        # the Flask-Session table, which is bound to the "sessions" database
        SQLALCHEMY_BINDS={"sessions": "sqlite://"},
        SECRET_KEY="k",
        TESTING=True,
    )
    db.init_app(app)
    with app.app_context():
        db.drop_all()
        db.create_all()
        db.session.add(User(email="admin@example.com", password="x", authenticated=True, admin=True))
        db.session.add(
            UserStudy(
                creator="admin@example.com",
                guid="g1",
                parent_plugin="sae_steering",
                settings=json.dumps(settings or {}),
                time_created=datetime.datetime.utcnow(),
                active=True,
                initialized=True,
            )
        )
        db.session.commit()
    return app


def add_participation(uuid="u1"):
    """Insert a participation of the seeded study; returns its id."""
    study = UserStudy.query.filter_by(guid="g1").first()
    p = Participation(
        user_study_id=study.id,
        time_joined=datetime.datetime.utcnow(),
        uuid=uuid,
        language="en",
        extra_data="{}",
    )
    db.session.add(p)
    db.session.commit()
    return p.id
