"""A block can end before its last round (study author, 2026-12-01): "Finish with this list".

From round 2 on, once the selection on the list on screen is confirmed, the list becomes the block's final list. The
server refuses the request in round 1, on the final list and before the selection is confirmed, logs a
block-finished-early event (round, rounds used, whether changes were pending), records finished_early / rounds_used in
the block's summary and keeps the list on screen as the block's last list for the recall page. Torch-free."""

from pathlib import Path

import pytest

from server.platform.eventlog.models import StudyEvent
from server.plugins.steering.service import block_finish
from tests.plugins.steering.flow_env import adjust, client_for, close, make_flow, post, show_first_list
from tests.plugins.steering.test_selection_weight_and_no_change import _settings
from tests.plugins.steering.test_text_requests import FakeText, PARSE

FINISH = "/sae_steering/finish-block-early"


@pytest.fixture()
def flow(tmp_path, monkeypatch):
    from server.plugins.steering.routes.steering import actions

    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _settings(0))
    monkeypatch.setattr(actions, "get_modality_strategy", lambda name: FakeText())
    yield app, pid, calls
    close(ctx)


def _state(client, **kw):
    with client.session_transaction() as s:
        s.update(kw)


def test_the_gating_is_checked_on_the_server(flow):
    app, pid, calls = flow
    # round 1: no steered list yet
    c = client_for(app, pid, iteration=1)
    r = post(c, FINISH, {})
    assert r.status_code == 400 and r.get_json()["message"] == block_finish.NOT_YET
    # round 2, selection not confirmed
    c = client_for(app, pid, iteration=2)
    _state(c, iteration_preferences_approved=False)
    r = post(c, FINISH, {})
    assert r.status_code == 400 and r.get_json()["message"] == block_finish.UNCONFIRMED
    # the final list (after the last round)
    c = client_for(app, pid, iteration=4)
    _state(c, iteration_locked_final=True)
    r = post(c, FINISH, {})
    assert r.status_code == 400 and r.get_json()["message"] == block_finish.ALREADY_FINAL
    assert StudyEvent.query.filter_by(participation_id=pid, type="block-finished-early").count() == 0
    with c.session_transaction() as s:
        assert not s.get("block_finish")


def test_finishing_at_round_2_logs_the_round_and_ends_the_block(flow):
    app, pid, calls = flow
    client = client_for(app, pid, iteration=1)
    show_first_list(client, calls)
    adjust(client, adjustments={"cluster_1": 0.5})  # the first list request: list 2 is on screen
    post(client, "/sae_steering/approve-preferences", {"liked_movies": [100004, 100006]})
    r = post(client, FINISH, {"pending_changes": True, "pending_count": 2})
    data = r.get_json()
    assert r.status_code == 200 and data["status"] == "ok" and data["round"] == 2 and data["rounds_used"] == 1
    assert data["is_final_of_study"] is False and data["pending_changes"] is True
    (event,) = StudyEvent.query.filter_by(participation_id=pid, type="block-finished-early").all()
    p = event.payload
    assert (p["round"], p["rounds_used"], p["max_rounds"], p["pending_changes"], p["pending_count"]) == (2, 1, 3, True, 2)
    assert p["recommendation_set_id"] is not None
    with client.session_transaction() as s:
        assert s["iteration_locked_final"] is True and s["iteration"] == 2  # no new list: the list on screen is final
    # the confirmed selection is the final selection, and no list request is accepted any more
    assert block_finish_fields(client, 2) == {"finished_early": True, "rounds_used": 1}
    refused = post(client, "/sae_steering/adjust-features", {"adjustments": {}, "interaction_mode": "cumulative",
                                                              "liked_movies": [], "preferences_approved": True,
                                                              "excluded_movies": [], "suppressed_features": []}).get_json()
    assert refused["status"] == "error" and refused["message"] == block_finish.ALREADY_FINAL
    assert post(client, FINISH, {}).status_code == 400  # not twice


def block_finish_fields(client, iteration):
    with client.application.test_request_context("/"):
        from flask import session

        with client.session_transaction() as s:
            session.update(dict(s))
        return block_finish.summary_fields(iteration)


def test_a_block_that_ran_to_its_final_list_says_so(flow):
    app, pid, calls = flow
    client = client_for(app, pid, iteration=4)
    assert block_finish_fields(client, 4) == {"finished_early": False, "rounds_used": 3}


def test_a_draft_text_request_is_discarded_and_logged_with_the_finish(tmp_path, monkeypatch):
    from server.plugins.steering.routes.steering import actions
    from server.plugins.steering.service import text_requests
    from tests.plugins.steering.test_text_requests import _settings as t_settings

    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, t_settings())  # block 1 is the text-bridge block
    try:
        monkeypatch.setattr(actions, "get_modality_strategy", lambda name: FakeText())
        client = client_for(app, pid, phase=0, iteration=2)  # round 2, the selection confirmed (client_for's default)
        post(client, PARSE, {"query": "more comedy, less action"})
        r = post(client, FINISH, {"pending_changes": False, "pending_count": 0}).get_json()
        assert r["status"] == "ok" and r["pending_changes"] is True  # the page said no; the server found the draft
        (event,) = StudyEvent.query.filter_by(participation_id=pid, type="block-finished-early").all()
        assert event.payload["pending_changes"] is True
        assert [c["query"] for c in event.payload["discarded_text_clauses"]] == ["comedy", "action"]
        with client.session_transaction() as s:
            assert s["text_requests"]["draft"] == {"text": "", "clauses": []}  # dropped, nothing committed
            assert s["text_requests"]["active"] == []
    finally:
        close(ctx)


def test_the_recall_page_shows_the_list_on_screen_at_the_finish(flow):
    from server.plugins.steering.persistence.models import SaeRecommendationItem, SaeRecommendationSet
    from server.plugins.steering.service import recall

    app, pid, calls = flow
    client = client_for(app, pid, iteration=1)
    show_first_list(client, calls)
    adjust(client, adjustments={"cluster_1": 0.5})
    post(client, "/sae_steering/approve-preferences", {"liked_movies": [100004]})
    on_screen = SaeRecommendationSet.query.filter_by(participation_id=pid, approach_index=0).order_by(
        SaeRecommendationSet.id.desc()).first()
    post(client, FINISH, {})
    # a list recorded after the finish (a reload of the page rebuilds the starting list) must not replace it
    from server.platform.persistence.db import db

    later = SaeRecommendationSet(**{c.name: getattr(on_screen, c.name) for c in SaeRecommendationSet.__table__.columns
                                    if c.name != "id"})
    later.iteration = on_screen.iteration + 5
    db.session.add(later)
    db.session.commit()
    ids = {it.rank: it.title for it in SaeRecommendationItem.query.filter_by(recommendation_set_id=on_screen.id)}
    shown = recall.last_list(pid, 0, limit=20)
    assert [x["title"] for x in shown] == [ids[k] for k in sorted(ids)][:20] and shown


def test_the_dashboard_counts_early_finishes_and_the_requests_per_part():
    from types import SimpleNamespace as NS

    from server.plugins.steering.results import activity

    def ev(t, **payload):
        return NS(type=t, payload=payload, approach_index=0, approach_id="s")

    early = activity.block_activity([ev("approach-started"), ev("block-finished-early", round=2, rounds_used=1),
                                     ev("approach-complete", finished_early=True, rounds_used=1)])
    full = activity.block_activity([ev("approach-started"), ev("approach-complete", finished_early=False, rounds_used=3)])
    old = activity.block_activity([ev("approach-started"), ev("approach-complete")])  # logged before 2026-12-01
    assert (early["early_finished"], early["rounds_used"]) == (1, 1)
    assert (full["early_finished"], full["rounds_used"]) == (0, 3)
    assert old["early_finished"] == 0 and "rounds_used" not in old


def test_the_participant_page_steps_show_the_early_finish():
    from server.plugins.steering.results import steps

    early = steps.describe({"type": "block-finished-early", "payload": {
        "round": 2, "rounds_used": 1, "max_rounds": 3, "pending_changes": True, "pending_count": 2}}, {})
    assert early[0] == "finished the block early with the list on screen" and early[1] == "round 2 of 3"
    assert "1 list request(s) sent" in early[2] and "2 change(s) waiting were dropped" in early[2]
    done = steps.describe({"type": "approach-complete", "approach_id": "s",
                           "payload": {"finished_early": True, "rounds_used": 1}}, {})
    assert done[2] == "finished early after 1 list request(s)"
    assert steps.describe({"type": "approach-complete", "approach_id": "s", "payload": {}}, {})[2] == ""
    from server.plugins.steering.results import participant_view

    assert "Finished the part early with the list on screen" in Path(participant_view.__file__).read_text()
