"""A deactivated ("closed") study takes no new participants (2026-11-28).

Before, only the platform's join page (participant_flow/routes.py, used when a study asks for participation details)
refused an inactive study; the steering study's own join (/sae_steering/join, both entry channels of the interface
studies) did not, so "Deactivate" stopped nobody. Now that join refuses a NEW participation of an inactive study on
both channels, with a plain page; a participant who already joined keeps going (the same browser re-opening the link
gets in, and no page after the join checks the flag)."""

import re
from pathlib import Path

from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db
from server.plugins.steering.persistence.models import SaeQuestionnaireResponse
from tests.plugins.steering.test_entry_channels import PID, _join, _parts, env  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]
PROLIFIC = {"PROLIFIC_PID": PID, "STUDY_ID": "s1", "SESSION_ID": "x1"}
CLOSED = "It no longer accepts new participants."
CLOSED_PROLIFIC = "It no longer accepts new participants, so please return the study on Prolific."


def _set_active(active):
    db.session.get(UserStudy, 1).active = active
    db.session.commit()


def test_a_closed_study_refuses_a_new_direct_participant_and_stores_nothing(env):
    _set_active(False)
    r = _join(env.test_client())
    page = r.get_data(as_text=True)
    assert r.status_code == 200 and 'id="refused-title">This study is closed</h1>' in page
    assert CLOSED in page and "Prolific" not in page.split('id="refused-closed"')[1].split("</p>")[0]
    assert _parts() == []


def test_a_closed_study_refuses_a_new_prolific_participant_and_stores_nothing(env):
    _set_active(False)
    page = _join(env.test_client(), **PROLIFIC).get_data(as_text=True)
    assert "This study is closed" in page and CLOSED_PROLIFIC in page
    assert _parts() == []


def test_an_open_study_joins_as_before(env):
    for params in ({}, PROLIFIC):
        r = _join(env.test_client(), **params)
        assert r.status_code == 302 and "/sae_steering/on-joined" in r.headers["Location"]
    assert len(_parts()) == 2


def test_a_participant_who_joined_before_closing_keeps_going(env, monkeypatch):
    client = env.test_client()
    assert _join(client).status_code == 302
    (participation,) = _parts()
    _set_active(False)
    # the same browser re-opens the link of the closed study: it gets in, no second participation
    r = _join(client)
    assert r.status_code == 302 and "/sae_steering/on-joined" in r.headers["Location"]
    assert len(_parts()) == 1
    # the steering page loads (its context is stubbed here: the model stack needs torch; the route and the template
    # run as in the study, and nothing on the way checks whether the study is open)
    from server.plugins.steering.routes.steering import views

    monkeypatch.setattr(views, "build_steering_page_context", lambda *a, **kw: _page_params())
    with client.session_transaction() as s:
        s.update({"approach_order": [0, 1], "approach_labels": ["A", "B"], "approach_order_logged": True,
                  "current_phase": 0, "iteration": 1})
    r = client.get("/sae_steering/steering")
    assert r.status_code == 200 and 'id="apply-btn"' in r.get_data(as_text=True)
    # its questionnaire after the block is accepted and stored
    with client.session_transaction() as s:
        s["pending_next_phase"] = 1
    r = client.post("/sae_steering/_advance-phase",
                    data={"final_questionnaire_data": "final_questionnaire_data", "csrf_token": "x", "p1a_accuracy": "5"})
    assert r.status_code == 302
    rows = SaeQuestionnaireResponse.query.filter_by(participation_id=participation.id).all()
    assert [(row.response_type, row.answers.get("p1a_accuracy")) for row in rows] == [("approach", "5")]


def test_a_block_questionnaire_sent_twice_is_stored_once(env):
    """The form of a block's questionnaire does not name its block. A second post of it (double click, back button)
    arrives when the session is already in the next block: it must not be stored as that block's answers, because
    the analysis keeps the first answer per block (found 2026-12-28)."""
    client = env.test_client()
    assert _join(client).status_code == 302
    (participation,) = _parts()
    form = {"final_questionnaire_data": "final_questionnaire_data", "csrf_token": "x"}
    with client.session_transaction() as s:
        s.update({"approach_order": [0, 1], "approach_labels": ["A", "B"], "approach_order_logged": True,
                  "current_phase": 0, "iteration": 1, "pending_next_phase": 1})
    assert client.post("/sae_steering/_advance-phase", data={**form, "p1a_accuracy": "7"}).status_code == 302
    # the same form again: no questionnaire is waiting, nothing is stored
    assert client.post("/sae_steering/_advance-phase", data={**form, "p1a_accuracy": "7"}).status_code == 302
    # the real questionnaire of the second block
    with client.session_transaction() as s:
        assert s["current_phase"] == 1
        s["pending_next_phase"] = None
    assert client.post("/sae_steering/_advance-phase", data={**form, "p1a_accuracy": "2"}).status_code == 302
    rows = SaeQuestionnaireResponse.query.filter_by(participation_id=participation.id).order_by(
        SaeQuestionnaireResponse.id).all()
    assert [(row.approach_index, row.answers.get("p1a_accuracy")) for row in rows] == [(0, "7"), (1, "2")]


def test_only_the_join_reads_whether_a_study_is_open():
    """No page after the join may start refusing a participant: in the steering plugin only the join route (and the
    study's set-up, which opens it) touches UserStudy.active."""
    readers = []
    for path in (ROOT / "server" / "plugins" / "steering").rglob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.search(r"\.active\b", line) and "enabled" not in line:
                readers.append("%s: %s" % (path.relative_to(ROOT), line.strip()))
    assert sorted(r.split(":")[0] for r in readers) == [
        "server/plugins/steering/routes/study.py", "server/plugins/steering/service/initialization.py"], readers
    assert any("open_to_new" in r for r in readers)


def _page_params():
    return dict(
        title="Approach A", features=[], iteration=1, max_iterations=3, steering_mode="sliders",
        enabled_modalities=["sliders", "reset"], enable_comparison=False, interaction_mode="cumulative",
        is_sequential=True, current_phase=0, total_phases=2, next_phase_name="", seed_adjustments={},
        has_phase_questionnaire_for_current_phase=True, all_clusters_catalog=[], preferences_approved=False,
        iteration_locked_final=False, num_recommendations=20, min_resolution_width=1280, min_resolution_height=600,
        min_resolution_error="", text_steering_composition_mode="replace", text_steering_max_chars=200,
        previous_text_query="", text_suggestions_enabled=False, toggle_default_weight=0.65, initial_recs_a=[],
        initial_recs_b=[], initial_recs=[],
    )
