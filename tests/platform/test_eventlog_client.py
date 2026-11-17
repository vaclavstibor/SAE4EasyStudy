"""Browser queue (eventlog.js) and the ingest endpoint.

Runs without torch/tensorflow (node is needed for the JS part):
    python -m pytest --noconftest tests/platform/test_eventlog_client.py
"""

import shutil
import time
import subprocess
from pathlib import Path

import pytest
from flask_wtf.csrf import generate_csrf

from server.platform.eventlog import F, outbox, register, replay_outbox
from server.platform.eventlog import routes as eventlog_routes
from server.platform.eventlog.models import StudyEvent
from server.platform.persistence.db import db
from tests._minimal_app import add_participation, make_app

register(
    "ui.click.test",
    [F("control", "str")],
    description="test",
    source="client",
)


def test_client_queue_in_node():
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    script = Path(__file__).with_name("eventlog_client_check.js")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "OK" in out.stdout


@pytest.fixture()
def client(tmp_path):
    app = make_app(tmp_path)
    app.register_blueprint(eventlog_routes.bp)

    @app.get("/token")
    def token():
        return generate_csrf()

    with app.app_context():
        pid = add_participation()
        # event types of the steering plugin are needed for realistic bodies
        from server.plugins.steering.service import event_types  # noqa: F401

        c = app.test_client()
        c.pid = pid
        c.token = c.get("/token").get_data(as_text=True)
        with c.session_transaction() as s:
            s["participation_id"] = pid
        yield c
        db.session.remove()


def _ev(i, **kw):
    ev = {
        "event_id": "e%d" % i,
        "type": "ui.click",
        "client_ts": "2026-11-17T10:00:00.000Z",
        "client_seq": i,
        "payload": {"control": "button", "label": "Go"},
    }
    ev.update(kw)
    return ev


def _post(c, events, token=None):
    return c.post(
        "/eventlog/ingest",
        json={"csrf_token": c.token if token is None else token, "events": events},
    )


def test_ingest_stores_batch_acks_ids_and_is_idempotent(client):
    r = _post(client, [_ev(1), _ev(2, approach_index=1, iteration=3)])
    assert r.status_code == 200 and r.json["acked"] == ["e1", "e2"] and r.json["inserted"] == 2
    again = _post(client, [_ev(1), _ev(2), _ev(3)])  # retry of a batch plus a new event
    assert again.json["duplicate"] == 2 and again.json["inserted"] == 1
    rows = StudyEvent.query.order_by(StudyEvent.seq).all()
    assert [r.event_id for r in rows] == ["e1", "e2", "e3"]
    assert rows[1].approach_index == 1 and rows[1].iteration == 3
    assert rows[0].source == "client" and rows[0].client_seq == 1
    assert rows[0].client_ts.year == 2026


def test_ingest_rejects_invalid_events_loudly_but_keeps_valid_ones(client):
    r = _post(client, [_ev(1), _ev(2, type="nope"), _ev(3, payload={"bogus": 1})])
    assert r.status_code == 200
    assert r.json["acked"] == ["e1"]
    assert {x["event_id"] for x in r.json["rejected"]} == {"e2", "e3"}
    assert StudyEvent.query.count() == 1
    all_bad = _post(client, [_ev(9, type="nope")])
    assert all_bad.status_code == 400 and all_bad.json["rejected"][0]["event_id"] == "e9"


def test_server_only_types_cannot_be_forged_by_the_browser(client):
    r = _post(client, [_ev(1, type="study-complete", payload={"status": "completed", "finished_at": "x"})])
    assert r.status_code == 400 and StudyEvent.query.count() == 0


def test_ingest_needs_participation_and_csrf_token(client):
    assert _post(client, [_ev(1)], token="wrong").status_code == 400
    fresh = client.application.test_client()  # no session
    r = fresh.post("/eventlog/ingest", json={"events": [_ev(1)]})
    assert r.status_code == 401
    assert StudyEvent.query.count() == 0


def test_ingest_malformed_body(client):
    assert client.post("/eventlog/ingest", data="not json").status_code == 400
    assert _post(client, [_ev(i) for i in range(201)]).status_code == 413


def test_beacon_style_body_without_content_type(client):
    """sendBeacon with a Blob may arrive as text/plain."""
    import json

    body = json.dumps({"csrf_token": client.token, "events": [_ev(1)]})
    r = client.post("/eventlog/ingest", data=body, content_type="text/plain")
    assert r.status_code == 200 and StudyEvent.query.count() == 1


def test_db_outage_acks_durably_and_replay_restores(client, monkeypatch):
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.orm import Session

    real = Session.commit
    state = {"left": 1}

    def commit(self):
        if state["left"]:
            state["left"] -= 1
            raise OperationalError("COMMIT", {}, Exception("database is locked"))
        return real(self)

    monkeypatch.setattr(Session, "commit", commit)
    eventlog_routes._last_replay[0] = time.time()  # no opportunistic replay inside this request
    r = _post(client, [_ev(1), _ev(2)])
    assert r.status_code == 200 and r.json["queued"] == 2 and r.json["acked"] == ["e1", "e2"]
    assert StudyEvent.query.count() == 0 and outbox.backlog() == 2
    assert replay_outbox()["inserted"] == 2 and StudyEvent.query.count() == 2


def test_script_is_served(client):
    r = client.get("/eventlog/static/eventlog.js")
    assert r.status_code == 200 and b"sendBeacon" in r.data
