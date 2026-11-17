"""Audit writes are transactional and mirrored in the append-only event log.

Runs without torch/tensorflow (the heavy ``imdb`` import is stubbed if missing):
    python -m pytest --noconftest tests/plugins/steering/test_audit_eventlog.py
"""

import json
import sys
import types
from types import SimpleNamespace

import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from sqlalchemy.exc import OperationalError  # noqa: E402

from server.platform.eventlog import outbox, replay_outbox  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.persistence.models import (  # noqa: E402
    SaeResetAction,
    SaeSteeringEvent,
    SaeTextSteeringMatch,
    SaeTextSteeringQuery,
)
from server.plugins.steering.service import audit  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402

SETTINGS = {
    "dataset": "ml-32m-filtered",
    "models": [
        {
            "id": "approach_a",
            "name": "Approach A",
            "base": "elsa",
            "sae": "TopKSAE-1024",
            "steering_mode": "both",
            "enabled_modalities": ["sliders", "text", "reset"],
        },
        {
            "id": "approach_b",
            "name": "Approach B",
            "base": "elsa",
            "sae": "TopKSAE-1024",
            "steering_mode": "toggles",
            "enabled_modalities": ["toggles", "reset"],
        },
    ],
    "comparison_mode": "sequential",
    "randomize_approach_order": False,
}


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path, settings=SETTINGS)
    with app.test_request_context("/"):  # get_effective_models reads the Flask session
        yield app
        db.session.remove()


def _events(pid):
    return StudyEvent.query.filter_by(participation_id=pid).order_by(StudyEvent.seq).all()


def test_reset_writes_row_envelope_and_event_together(app):
    pid = add_participation()
    audit.record_global_reset(
        participation_id=pid, approach_index=0, iteration=1, trigger="manual-ui-reset"
    )
    events = _events(pid)
    assert [e.type for e in events] == ["study-started", "approach-started", "global-reset"]
    assert [e.seq for e in events] == [1, 2, 3]
    reset = events[-1]
    assert reset.condition == "both" and reset.approach_id == "approach_a"
    assert reset.iteration == 1 and reset.payload["trigger"] == "manual-ui-reset"
    row = SaeResetAction.query.one()
    assert reset.payload["refs"]["sae_reset_action"] == row.id
    assert SaeSteeringEvent.query.filter_by(event_type="global-reset").count() == 1


def test_failure_midway_leaves_no_partial_rows_and_event_is_replayable(app, monkeypatch):
    """The typed row fails to flush: nothing is committed, the events wait in the outbox."""
    pid = add_participation()
    from sqlalchemy import event as sa_event

    armed = {"on": True}

    def boom(conn, cursor, statement, *a):
        if armed["on"] and statement.startswith("INSERT INTO sae_reset_action"):
            raise OperationalError(statement, {}, Exception("database is locked"))

    sa_event.listen(db.engine, "before_cursor_execute", boom)
    try:
        audit.record_global_reset(participation_id=pid, approach_index=0, iteration=2)
    finally:
        armed["on"] = False
        sa_event.remove(db.engine, "before_cursor_execute", boom)
    assert SaeResetAction.query.count() == 0
    assert SaeSteeringEvent.query.count() == 0  # legacy envelope rolled back too
    assert StudyEvent.query.count() == 0
    assert outbox.backlog() >= 1
    stats = replay_outbox()
    assert stats["inserted"] == 3 and stats["kept"] == 0
    assert [e.type for e in _events(pid)] == ["study-started", "approach-started", "global-reset"]
    assert all(e.replayed for e in _events(pid))


def test_contract_error_rolls_back_and_raises(app):
    pid = add_participation()
    with pytest.raises(audit.AuditContractError):
        audit.record_questionnaire_response("approach", {}, participation_id=pid)
    assert StudyEvent.query.count() == 0


def test_invalid_event_type_is_rejected_loudly(app):
    from server.platform.eventlog import EventValidationError

    pid = add_participation()
    with pytest.raises(EventValidationError):
        audit.record_event(
            "made-up-type", participation_id=pid, approach_index=0, raw_payload={"x": 1}
        )
    assert StudyEvent.query.count() == 0 and SaeSteeringEvent.query.count() == 0


def test_text_steering_event_has_query_features_and_refs(app):
    pid = add_participation()
    resolved = SimpleNamespace(
        features=[{"id": "c1", "label": "Horror", "weight": -0.5, "match_score": 0.8}],
        adjustments={"c1": -0.5},
        metadata={"segments": [{"text": "less horror"}], "text_evidence": None},
    )
    audit.record_text_steering(
        "less horror",
        resolved,
        participation_id=pid,
        approach_index=0,
        active_model={"steering_mode": "both"},
        iteration=1,
        implicit=True,
    )
    ev = [e for e in _events(pid) if e.type == "text-steering-parsed"][0]
    assert ev.payload["query"] == "less horror" and ev.payload["implicit"] is True
    assert ev.payload["features"][0]["id"] == "c1"
    q = SaeTextSteeringQuery.query.one()
    assert ev.payload["refs"]["sae_text_steering_query"] == q.id
    assert SaeTextSteeringMatch.query.count() == 1


def test_complete_study_run_sets_finished_in_one_transaction(app):
    from server.platform.persistence.base_models import Participation

    pid = add_participation()
    audit.complete_study_run(pid)
    assert db.session.get(Participation, pid).time_finished is not None
    assert "study-complete" in [e.type for e in _events(pid)]


def test_events_survive_json_roundtrip(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    for e in _events(pid):
        json.dumps(e.payload)
