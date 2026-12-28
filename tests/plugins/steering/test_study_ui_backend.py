"""The server side of the study page of 2026-12-11 (torch-free): the keys, the selection step, the one study goal, the
best/worst final questions, the recall aid built from the selections, the history of marks (C) and the completeness rules.

The keys and their defaults (study_config.py): selection_scope every_list | legacy, allow_finish_early (false),
goal_scope study | block, final_comparison_format best_worst | ranking, grid_rows (2), click_history_editable (true).
The earlier behaviour stays testable behind the keys (qa/configs/study_s_t_c_legacy_ui.json and the older test files)."""

import importlib.util
import itertools
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog.export import WITHHELD, redact_payload  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import audit, completeness, goals, ranking, recall, selections  # noqa: E402
from server.plugins.steering.service import participation as part  # noqa: E402
from server.plugins.steering.study_config import (  # noqa: E402
    config_errors,
    first_gated_list,
    grid_columns,
    grid_columns_of,
    list_size_error,
    normalize_study_config,
    selection_signal_weight_of,
    step_state_of,
)
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.flow_env import CATALOGUE, adjust, client_for, close, make_flow, post  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
NEW = json.loads((REPO / "qa/configs/study_s_t_c.json").read_text(encoding="utf-8"))
NEW_FEATURE = json.loads((REPO / "qa/configs/study_s_t_c_feature.json").read_text(encoding="utf-8"))
LEGACY = json.loads((REPO / "qa/configs/study_s_t_c_legacy_ui.json").read_text(encoding="utf-8"))
TWO_WAY = json.loads((REPO / "qa/configs/study_s_vs_t.json").read_text(encoding="utf-8"))
FINAL_Q = NEW["questionnaire_file"]
BLOCK_Q = "sae_interface_study_block_questionnaire.html"


def _events(pid, etype, approach_index=None):
    q = StudyEvent.query.filter_by(participation_id=pid, type=etype)
    if approach_index is not None:
        q = q.filter_by(approach_index=approach_index)
    return q.order_by(StudyEvent.seq).all()


# ---- the keys ---------------------------------------------------------------------------------------------------------


def test_the_new_keys_have_the_defaults_of_the_study_page():
    conf = normalize_study_config({})
    assert (conf["selection_scope"], conf["allow_finish_early"], conf["goal_scope"], conf["final_comparison_format"],
            conf["grid_rows"], conf["click_history_editable"]) == ("every_list", False, "study", "best_worst", 2, True)
    # an unknown value is the default, a given value is kept
    odd = normalize_study_config({"selection_scope": "first_list", "goal_scope": "x", "final_comparison_format": "pick",
                                  "grid_rows": "many"})
    assert (odd["selection_scope"], odd["goal_scope"], odd["final_comparison_format"], odd["grid_rows"]) == (
        "every_list", "study", "best_worst", 2)
    legacy = normalize_study_config({"selection_scope": "legacy", "allow_finish_early": True, "goal_scope": "block",
                                     "final_comparison_format": "ranking", "grid_rows": 3, "click_history_editable": False})
    assert (legacy["selection_scope"], legacy["allow_finish_early"], legacy["goal_scope"],
            legacy["final_comparison_format"], legacy["grid_rows"], legacy["click_history_editable"]) == (
        "legacy", True, "block", "ranking", 3, False)


def test_the_shipped_three_way_configs_carry_the_new_defaults_and_the_old_one_keeps_the_old_behaviour():
    for raw in (NEW, NEW_FEATURE):
        assert (raw["selection_scope"], raw["allow_finish_early"], raw["goal_scope"], raw["final_comparison_format"],
                raw["grid_rows"], raw["click_history_editable"]) == ("every_list", False, "study", "best_worst", 2, True)
        assert raw["num_recommendations"] == 20 and raw["selection_signal_weight"] == 0
        assert "choose the best and the worst approach" in raw["text_overrides"]["study_intro"]
        assert "rank the three" not in raw["text_overrides"]["study_intro"]
        assert config_errors(raw) == []
    assert (LEGACY["selection_scope"], LEGACY["allow_finish_early"], LEGACY["goal_scope"],
            LEGACY["final_comparison_format"]) == ("legacy", True, "block", "ranking")
    # the legacy copy equals the shipped file apart from the interface keys and the wording (nothing of the maths moved)
    skip = {"_comment", "selection_scope", "allow_finish_early", "goal_scope", "final_comparison_format", "grid_rows",
            "click_history_editable", "text_overrides"}
    assert {k: v for k, v in LEGACY.items() if k not in skip} == {k: v for k, v in NEW.items() if k not in skip}
    # the pre-registered two-way study keeps the earlier page behaviour, written out
    assert (TWO_WAY["selection_scope"], TWO_WAY["goal_scope"], TWO_WAY["allow_finish_early"]) == ("legacy", "block", True)


@pytest.mark.parametrize("count, columns", [(12, 6), (14, 7), (20, 10), (2, 1), (30, 15)])
def test_the_columns_come_from_the_count_in_two_full_rows(count, columns):
    assert grid_columns(count) == columns and grid_columns_of({"num_recommendations": count}) == columns
    assert columns * 2 == count and list_size_error({"num_recommendations": count}) is None


def test_grid_columns_follow_the_configured_rows_and_the_default_is_20_in_two_rows_of_10():
    assert grid_columns_of({}) == 10  # the experimental default: 20 movies, 2 x 10
    assert grid_columns(12, 3) == 4 and grid_columns_of({"num_recommendations": 12, "grid_rows": 3}) == 4
    assert grid_columns_of({"num_recommendations": 20, "grid_rows": "bad"}) == 10
    assert list_size_error({"num_recommendations": 12, "grid_rows": 3}) is None
    assert "multiple of 3" in list_size_error({"num_recommendations": 14, "grid_rows": 3})
    # a count that is not a whole number of rows still gets the rounded-up columns (the config check refuses it)
    assert grid_columns(13) == 7


def test_the_config_check_names_each_problem():
    assert config_errors({"num_recommendations": 21}) and "even" in config_errors({"num_recommendations": 21})[0]
    assert any("Grid rows" in m for m in config_errors({"grid_rows": 9}))
    assert any("selection_scope" in m for m in config_errors({"selection_scope": "first_list"}))
    assert any("final_comparison_format" in m for m in config_errors({"final_comparison_format": "single_choice"}))
    assert any("goal_scope" in m for m in config_errors({"goal_scope": "per_part"}))
    assert config_errors({"selection_scope": "legacy", "goal_scope": "block", "grid_rows": 2}) == []


def test_every_list_selections_have_exactly_zero_weight_whatever_the_config_says():
    model = {"selection_signal_weight": 0.5}
    assert selection_signal_weight_of({"selection_scope": "every_list", "selection_signal_weight": 0.5}, model) == 0.0
    assert selection_signal_weight_of({}, model) == 0.0  # the default scope is every_list
    assert selection_signal_weight_of({"selection_scope": "legacy"}, model) == 0.5  # the earlier behaviour
    assert (first_gated_list({}), first_gated_list({"selection_scope": "legacy"})) == (1, 2)


@pytest.mark.parametrize("scope, iteration, approved, final, expected", [
    ("every_list", 1, False, False, "select"), ("every_list", 1, True, False, "steer"),
    ("every_list", 3, False, False, "select"), ("every_list", 3, True, False, "steer"),
    ("every_list", 4, False, True, "final"), ("every_list", 4, True, True, "final"),
    ("legacy", 1, False, False, "steer"), ("legacy", 2, False, False, "select"), ("legacy", 2, True, False, "steer"),
    ("legacy", 4, True, True, "final"),
])
def test_the_step_state_is_one_rule_for_every_condition(scope, iteration, approved, final, expected):
    conf = {"selection_scope": scope}
    assert step_state_of(conf, iteration=iteration, approved=approved, locked_final=final) == expected


# ---- the selection step, through the routes ----------------------------------------------------------------------------


def _three_way(**extra):
    base = {"base": "elsa", "sae": "TopKSAE-1024", "selection_signal_weight": 0.5}
    conf = {
        "models": [
            {"id": "s", "name": "S", "steering_mode": "sliders", "enabled_modalities": ["sliders", "reset"], **base},
            {"id": "t", "name": "T", "steering_mode": "text", "enabled_modalities": ["text", "reset"], **base},
            {"id": "c", "name": "C", "steering_mode": "examples", "enabled_modalities": ["examples", "reset"], **base},
        ],
        "comparison_mode": "sequential", "enable_comparison": True, "randomize_approach_order": False,
        "reranking_strategy": "latent-centroid", "num_iterations": 3, "num_recommendations": 20,
        "selection_signal_weight": 0.5,  # a positive config weight: every_list must still make it exactly 0
    }
    conf.update(extra)
    return conf


@pytest.fixture()
def flow(tmp_path, monkeypatch):
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _three_way())
    yield app, pid, calls
    close(ctx)


def _rows(ids):
    return [{"movie_idx": m, "title": "Movie %d" % m, "metadata": "Drama", "url": "https://img.example/%d.jpg" % m}
            for m in ids]


def _record_list(app, pid, phase, iteration, ids):
    with app.test_request_context("/"):
        from flask import session

        session.update(participation_id=pid, approach_order=[0, 1, 2], approach_order_logged=True, current_phase=phase)
        audit.record_recommendation_set(_rows(ids), participation_id=pid, approach_index=phase, iteration=iteration,
                                        list_id="recs-single", steering_mode="sliders", debug_payload={})


def _unconfirmed(client, iteration=1, phase=None):
    with client.session_transaction() as s:
        s["iteration"] = iteration
        s["iteration_preferences_approved"] = False
        s["iteration_locked_final"] = False
        if phase is not None:
            s["current_phase"] = phase


def _click(client, movie, rank, action="like", iteration=None):
    """A click on a poster as the page sends it: the round is the list the page shows (the session's, unless a stale tab)."""
    if iteration is None:
        with client.session_transaction() as s:
            iteration = int(s.get("iteration", 1))
    r = post(client, "/sae_steering/log-movie-feedback",
             {"movie_id": movie, "action": action, "iteration": iteration, "rank": rank, "list_id": "recs-single"})
    assert r.status_code == 200, r.get_data(as_text=True)


def _select_step(client, ids):
    for rank, movie in enumerate(ids, start=1):
        _click(client, movie, rank)
    r = post(client, "/sae_steering/approve-preferences", {"liked_movies": list(ids)})
    assert r.status_code == 200
    return r.get_json()


def _shape(pid, phase):
    """What the select step left in the log of one block: event types and the keys of each payload, in order."""
    rows = [e for e in StudyEvent.query.filter_by(participation_id=pid, approach_index=phase).order_by(StudyEvent.seq)
            if e.type in ("movie-feedback", "preferences-approved")]
    return [(e.type, e.iteration, sorted(e.payload)) for e in rows]


def test_the_select_step_logs_the_same_events_in_sliders_text_and_clicks(flow):
    app, pid, calls = flow
    ids = [CATALOGUE[1], CATALOGUE[4], CATALOGUE[7]]
    shapes, answers = [], []
    for phase in (0, 1, 2):  # S, T, C
        client = client_for(app, pid, phase=phase, order=[0, 1, 2], iteration=1)
        _unconfirmed(client, 1)
        _record_list(app, pid, phase, 1, CATALOGUE[:20])
        _click(client, ids[2], 8)
        _click(client, ids[2], 8, action="neutral")  # a tick taken back
        answers.append(_select_step(client, ids))
        shapes.append(_shape(pid, phase))
    assert shapes[0] == shapes[1] == shapes[2] and len(shapes[0]) == 6  # 2 + 3 clicks and the confirmation
    assert shapes[0][-1][0] == "preferences-approved"
    assert answers[0] == answers[1] == answers[2] == {
        "status": "ok", "approved": True, "list_number": 1, "selection_scope": "starting", "is_final_confirmation": False}
    for phase in (0, 1, 2):
        feedback = [e.payload for e in _events(pid, "movie-feedback", phase)]
        assert [(p["movie_id"], p["action"]) for p in feedback] == [
            (ids[2], "like"), (ids[2], "neutral"), (ids[0], "like"), (ids[1], "like"), (ids[2], "like")]
        assert {(p["list_number"], p["selection_scope"]) for p in feedback} == {(1, "starting")}
        (approved,) = _events(pid, "preferences-approved", phase)
        assert approved.payload == {"liked_movies": ids, "is_final_confirmation": False, "list_number": 1,
                                    "selection_scope": "starting", "n_selected": 3}
        assert approved.iteration == 1


def test_a_later_list_is_a_monitoring_selection_and_the_final_list_confirms_as_final(flow):
    app, pid, calls = flow
    client = client_for(app, pid, phase=0, iteration=2)
    _unconfirmed(client, 2)
    _record_list(app, pid, 0, 2, CATALOGUE[20:40])
    _click(client, CATALOGUE[22], 3)
    r = post(client, "/sae_steering/approve-preferences", {"liked_movies": [CATALOGUE[22]]}).get_json()
    assert (r["list_number"], r["selection_scope"], r["is_final_confirmation"]) == (2, "monitoring", False)
    (fb,) = _events(pid, "movie-feedback", 0)
    assert (fb.payload["list_number"], fb.payload["selection_scope"]) == (2, "monitoring")
    _unconfirmed(client, 4)
    with client.session_transaction() as s:
        s["iteration_locked_final"] = True
    r = post(client, "/sae_steering/approve-preferences", {"liked_movies": []}).get_json()  # zero selected is allowed
    assert (r["list_number"], r["selection_scope"], r["is_final_confirmation"]) == (4, "monitoring", True)


def test_the_ticks_of_the_list_on_screen_survive_a_reload_and_a_new_list_starts_empty(flow):
    app, pid, calls = flow
    client = client_for(app, pid, phase=0, iteration=1)
    _unconfirmed(client, 1)
    _record_list(app, pid, 0, 1, CATALOGUE[:20])
    _click(client, CATALOGUE[2], 3)
    _click(client, CATALOGUE[5], 6)
    _click(client, CATALOGUE[2], 3, action="neutral")
    with client.session_transaction() as s:
        assert selections.SESSION_KEY in s
    with client.application.test_request_context("/"):
        from flask import session

        with client.session_transaction() as s:
            session.update(dict(s))
        state = selections.page_state()
    assert state == {"ids": [CATALOGUE[5]], "list_number": 1, "confirmed": False}
    with client.session_transaction() as s:
        s["iteration"] = 2  # the next list: nothing is ticked yet
    with client.application.test_request_context("/"):
        from flask import session

        with client.session_transaction() as s:
            session.update(dict(s))
        assert selections.page_state() == {"ids": [], "list_number": 2, "confirmed": False}


# ---- the starting list of a later block opens with the earlier selection filled in (2026-12-17) ----------------------------

def _build_starting_list(app, client, conf, phase, list_ids):
    """What building the steering page does for the selection of block ``phase``'s starting list (the session of the
    client goes in and its ticks come out again). Returns (page_state, the ids filled in)."""
    from server.plugins.steering.service import session_controller as sc

    keys = (selections.SESSION_KEY, selections.PREFILL_KEY)
    with app.test_request_context("/"):
        from flask import session

        with client.session_transaction() as s:
            session.update(dict(s))
        sc._prefill_starting_selection(normalize_study_config(conf), phase, _rows(list_ids), {})
        out = (selections.page_state(), selections.prefilled_ids())
        kept = {k: session.get(k) for k in keys}
    with client.session_transaction() as s:
        for key, value in kept.items():
            if value is None:
                s.pop(key, None)
            else:
                s[key] = value
    return out


def test_the_starting_list_of_a_later_block_opens_with_the_earlier_selection_and_the_log_says_so(flow):
    """The author and the supervisor, 2026-12-17: the starting list is the same in the three blocks, so the participant
    selects on it once; in the second and third block it opens with that selection filled in, and they change it or
    confirm it. The log says what was filled in (never as a click) and what the participant changed."""
    app, pid, calls = flow
    conf = _three_way()
    first = CATALOGUE[:20]
    a, b, c, d = CATALOGUE[1], CATALOGUE[4], CATALOGUE[7], CATALOGUE[9]

    # block 1: nothing is filled in; the participant selects a, b, c
    client = client_for(app, pid, phase=0, order=[0, 1, 2], iteration=1)
    _unconfirmed(client, 1)
    _record_list(app, pid, 0, 1, first)
    assert _build_starting_list(app, client, conf, 0, first) == ({"ids": [], "list_number": 1, "confirmed": False}, [])
    _select_step(client, [c, a, b])
    assert not _events(pid, "selection-prefilled")

    # block 2: the option off, or the earlier page (no selection on the starting list): nothing is filled in
    client = client_for(app, pid, phase=1, order=[0, 1, 2], iteration=1)
    _unconfirmed(client, 1)
    _record_list(app, pid, 1, 1, first)
    for off in ({"prefill_starting_selection": False}, {"selection_scope": "legacy"}):
        assert _build_starting_list(app, client, _three_way(**off), 1, first)[0]["ids"] == []
    assert not _events(pid, "selection-prefilled")

    # block 2: the selection of block 1 is ticked, in the order of the list
    state, filled = _build_starting_list(app, client, conf, 1, first)
    assert state == {"ids": [a, b, c], "list_number": 1, "confirmed": False} and filled == [a, b, c]
    (event,) = _events(pid, "selection-prefilled", 1)
    assert event.iteration == 1 and event.payload["recommendation_set_id"] is not None
    assert {k: v for k, v in event.payload.items() if k != "recommendation_set_id"} == {
        "list_number": 1, "selection_scope": "starting", "source_approach_index": 0, "movie_ids": [a, b, c],
        "n_prefilled": 3, "not_on_list": []}
    feedback = [e.payload for e in _events(pid, "movie-feedback", 1)]
    assert [(p["movie_id"], p["action"], p["rank"], p["prefilled"]) for p in feedback] == [
        (a, "like", 2, True), (b, "like", 5, True), (c, "like", 8, True)]
    assert {(p["list_number"], p["selection_scope"]) for p in feedback} == {(1, "starting")}

    # a reload fills nothing in again, and keeps what the participant made of the selection
    _click(client, b, 5, action="neutral")
    _click(client, d, 10)
    state, filled = _build_starting_list(app, client, conf, 1, first)
    assert state["ids"] == [a, c, d] and filled == [a, b, c] and len(_events(pid, "selection-prefilled", 1)) == 1
    clicks = [e.payload for e in _events(pid, "movie-feedback", 1)][3:]
    assert [(p["movie_id"], p["action"]) for p in clicks] == [(b, "neutral"), (d, "like")]
    assert all("prefilled" not in p for p in clicks)                               # a click is a click

    # the confirmation says what was filled in, what was taken out and what was added
    r = post(client, "/sae_steering/approve-preferences", {"liked_movies": [a, c, d], "selected_on_list": [a, c, d]})
    assert r.status_code == 200
    (approved,) = _events(pid, "preferences-approved", 1)
    assert approved.payload == {
        "liked_movies": [a, c, d], "is_final_confirmation": False, "list_number": 1, "selection_scope": "starting",
        "n_selected": 3, "prefilled_movie_ids": [a, b, c], "prefill_source_approach_index": 0,
        "prefill_removed": [b], "prefill_added": [d]}
    # everything that reads the selections of a list (the recall aid, the block summary) sees the filled-in movies
    assert [m["movie_id"] for m in selections.selected_by_list(pid, 1)[1]] == [a, c, d]
    assert selections.starting_confirmation(pid, 1) == sorted([a, c, d])

    # block 3: the latest earlier confirmation is filled in (block 2's); a movie that is not on the list is left out
    client = client_for(app, pid, phase=2, order=[0, 1, 2], iteration=1)
    _unconfirmed(client, 1)
    shorter = [m for m in CATALOGUE[:21] if m != d]
    _record_list(app, pid, 2, 1, shorter)
    state, filled = _build_starting_list(app, client, conf, 2, shorter)
    assert state["ids"] == filled == [a, c]
    (event,) = _events(pid, "selection-prefilled", 2)
    assert (event.payload["source_approach_index"], event.payload["movie_ids"], event.payload["not_on_list"]) == (1, [a, c], [d])
    # confirmed as it is: nothing removed, nothing added
    post(client, "/sae_steering/approve-preferences", {"liked_movies": [a, c], "selected_on_list": [a, c]})
    (approved,) = _events(pid, "preferences-approved", 2)
    assert (approved.payload["prefilled_movie_ids"], approved.payload["prefill_removed"], approved.payload["prefill_added"],
            approved.payload["prefill_source_approach_index"]) == ([a, c], [], [], 1)
    # a later list of the block is never filled in, and its confirmation carries no pre-fill fields
    _unconfirmed(client, 2)
    _record_list(app, pid, 2, 2, CATALOGUE[20:40])
    assert _build_starting_list(app, client, conf, 2, CATALOGUE[20:40]) == ({"ids": [], "list_number": 2, "confirmed": False}, [])
    post(client, "/sae_steering/approve-preferences", {"liked_movies": [a, c], "selected_on_list": []})
    assert "prefilled_movie_ids" not in _events(pid, "preferences-approved", 2)[-1].payload


def test_nothing_is_filled_in_when_the_earlier_block_selected_nothing_or_never_confirmed(flow):
    app, pid, calls = flow
    conf = _three_way()
    first = CATALOGUE[:20]
    # block 1 confirmed with zero movies (allowed): block 2 opens empty and logs no pre-fill
    client = client_for(app, pid, phase=0, order=[0, 1, 2], iteration=1)
    _unconfirmed(client, 1)
    _record_list(app, pid, 0, 1, first)
    _select_step(client, [])
    client = client_for(app, pid, phase=1, order=[0, 1, 2], iteration=1)
    _unconfirmed(client, 1)
    _record_list(app, pid, 1, 1, first)
    assert _build_starting_list(app, client, conf, 1, first) == ({"ids": [], "list_number": 1, "confirmed": False}, [])
    assert not _events(pid, "selection-prefilled") and not _events(pid, "movie-feedback", 1)
    r = post(client, "/sae_steering/approve-preferences", {"liked_movies": [CATALOGUE[3]], "selected_on_list": [CATALOGUE[3]]})
    assert r.status_code == 200 and "prefilled_movie_ids" not in _events(pid, "preferences-approved", 1)[-1].payload


def test_the_prefill_is_a_study_option_that_is_on_unless_switched_off():
    assert normalize_study_config({})["prefill_starting_selection"] is True
    assert normalize_study_config({"prefill_starting_selection": False})["prefill_starting_selection"] is False
    assert normalize_study_config(NEW_FEATURE)["prefill_starting_selection"] is True


def test_the_gate_asks_for_a_confirmed_selection_on_the_starting_list_with_every_list_only(tmp_path, monkeypatch):
    for scope, first_list_refused in (("every_list", True), ("legacy", False)):
        sub = tmp_path / scope
        sub.mkdir()
        app, pid, calls, ctx = make_flow(sub, monkeypatch, _three_way(selection_scope=scope))
        try:
            client = client_for(app, pid, iteration=1)
            _unconfirmed(client, 1)
            body = {"adjustments": {"cluster_1": 0.5}, "interaction_mode": "cumulative", "liked_movies": [],
                    "preferences_approved": False, "excluded_movies": [], "suppressed_features": []}
            r = post(client, "/sae_steering/adjust-features", body).get_json()
            if first_list_refused:
                assert r["status"] == "error" and "confirm your movie selections" in r["message"]
                with client.session_transaction() as s:
                    assert s["iteration"] == 1  # nothing happened
                assert adjust(client, adjustments={"cluster_1": 0.5})["iteration"] == 2  # confirmed: it goes on
            else:
                assert r["status"] == "success" and r["iteration"] == 2
            # from list 2 on both scopes ask
            _unconfirmed(client, 2)
            r = post(client, "/sae_steering/adjust-features", dict(body, adjustments={"cluster_2": 0.5})).get_json()
            assert r["status"] == "error" and "confirm" in r["message"]
        finally:
            close(ctx)


def _seed_spy(monkeypatch):
    from server.plugins.steering.service import iteration_controller as ic

    seen = []
    monkeypatch.setattr(ic, "update_elsa_seed_with_likes", lambda *a, **kw: seen.append((a, kw)))
    return seen


def test_a_selection_is_inert_the_list_and_the_request_to_the_recommender_are_the_same(tmp_path, monkeypatch):
    """The monitoring selection never changes the recommender: with and without ticks, with the earlier page's habit of
    listing the ticked ids as excluded, the returned list, the call to the recommender and the state are the same."""
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _three_way(selection_scope="every_list"))
    seeds = _seed_spy(monkeypatch)
    try:
        pid2 = add_participation("u-flow-2")
        first = CATALOGUE[:20]
        picked = [first[1], first[4], CATALOGUE[300]]  # the last one is not on the list: the exclusions would show it
        out = []
        for who, liked, excluded in ((pid, [], []), (pid2, picked, picked)):
            client = client_for(app, who, phase=0, iteration=1)
            with client.session_transaction() as s:
                s["last_shown_movies_per_phase"] = {"0": first}
            data = adjust(client, liked=liked, adjustments={"cluster_1": 0.5}, excluded_movies=excluded)
            out.append(([row["movie_idx"] for row in data["recommendations"]], data["iteration"]))
            with client.session_transaction() as s:
                out[-1] += (s.get("boosted_liked_ids"), sorted(s.get("seed_genres") or []),
                            s.get("excluded_movies_from_text"))
        assert out[0][:2] == out[1][:2]
        assert out[0][2:] == ([], ["Comedy", "Drama"], None) == out[1][2:]
        assert calls[0] == calls[2] and calls[1] == calls[3]  # the calls to the recommender (the list, and the one
        # without the round's step): the same exclusions, steering and parameters
        assert CATALOGUE[300] not in calls[2]["selected_movies"]  # a ticked movie is not excluded
        assert seeds == []  # the profile was never touched (weight exactly 0 although the config says 0.5)
    finally:
        close(ctx)


def test_the_earlier_page_keeps_its_behaviour_behind_the_key(tmp_path, monkeypatch):
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _three_way(selection_scope="legacy"))
    seeds = _seed_spy(monkeypatch)
    try:
        client = client_for(app, pid, phase=0, iteration=1)
        adjust(client, liked=[CATALOGUE[1]], adjustments={"cluster_1": 0.5})
        assert len(seeds) == 1 and seeds[0][1]["like_weight"] == 0.5  # a positive weight feeds the profile
    finally:
        close(ctx)


# ---- Finish this list ---------------------------------------------------------------------------------------------------


def test_finishing_a_list_early_is_refused_by_the_server_unless_the_study_allows_it(tmp_path, monkeypatch):
    for allowed in (False, True):
        sub = tmp_path / str(allowed)
        sub.mkdir()
        app, pid, calls, ctx = make_flow(sub, monkeypatch, _three_way(allow_finish_early=allowed))
        try:
            client = client_for(app, pid, phase=0, iteration=2)
            r = post(client, "/sae_steering/finish-block-early", {})
            if allowed:
                assert r.status_code == 200 and r.get_json()["status"] == "ok"
            else:
                assert r.status_code == 403 and r.get_json()["status"] == "error"
                assert _events(pid, "block-finished-early") == []
                with client.session_transaction() as s:
                    assert not s.get("block_finish") and not s.get("iteration_locked_final")
        finally:
            close(ctx)


def _complete_participation(app, pid, *, phase=0, finish_goal=True, early=False):
    """One block of a one-approach study through the routes and the audit: the starting list, three requests and the final
    list, each with its selection and confirmation, then the questionnaires and the end."""
    client = client_for(app, pid, phase=phase, iteration=1, order=[0])
    for number in range(1, 5):
        _unconfirmed(client, number, phase)
        if number == 4:
            with client.session_transaction() as s:
                s["iteration_locked_final"] = True
        _record_list(app, pid, phase, min(number, 3), CATALOGUE[20 * (number - 1):20 * number])
        _select_step(client, [CATALOGUE[20 * (number - 1) + 2]])
        if number < 4:
            with client.session_transaction() as s:
                s["last_shown_movies_per_phase"] = {str(phase): CATALOGUE[20 * (number - 1):20 * number]}
            data = adjust(client, adjustments={"cluster_%d" % number: 0.3})
            assert data["status"] == "success"
    return client


def _one_approach_conf(**extra):
    conf = {"models": [{"id": "s", "name": "S", "base": "elsa", "sae": "TopKSAE-1024", "steering_mode": "sliders",
                        "enabled_modalities": ["sliders", "reset"], "selection_signal_weight": 0,
                        "phase_questionnaire_file": "phase.html"}],
            "comparison_mode": "none", "reranking_strategy": "latent-centroid", "num_iterations": 3,
            "num_recommendations": 20, "selection_signal_weight": 0, "questionnaire_file": "final.html",
            "require_goal": True}
    conf.update(extra)
    return conf


def test_a_whole_run_without_finishing_early_is_complete_and_every_list_has_its_confirmed_selection(tmp_path, monkeypatch):
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _one_approach_conf())
    try:
        _complete_participation(app, pid)
        audit.record_event("elicitation-completed", participation_id=pid, allow_no_approach=True, modality="elicitation",
                           raw_payload={"selected_movies": []})
        audit.record_study_goal("a quiet evening film", participation_id=pid)
        audit.complete_approach_run(0, participation_id=pid, summary={"approach_name": "S", "iterations_used": 4})
        audit.record_questionnaire_response("approach", {"p1a_accuracy": "4"}, participation_id=pid, approach_index=0,
                                            questionnaire_file="phase.html")
        audit.record_questionnaire_response("final", {"know_author": "no"}, participation_id=pid,
                                            questionnaire_file="final.html")
        audit.complete_study_run(pid)
        assert [e.iteration for e in _events(pid, "preferences-approved", 0)] == [1, 2, 3, 4]
        assert [e.payload["list_number"] for e in _events(pid, "preferences-approved", 0)] == [1, 2, 3, 4]
        assert _events(pid, "preferences-approved", 0)[-1].payload["is_final_confirmation"] is True
        (verdict,) = [e for e in _events(pid, "completeness-checked")]
        assert verdict.payload["complete"] is True and verdict.payload["missing"] == [], verdict.payload["missing"]
        assert verdict.payload["rules_version"] == completeness.RULES_VERSION == 4
        assert _events(pid, "block-finished-early") == []
    finally:
        close(ctx)


# ---- the completeness rules -----------------------------------------------------------------------------------------------


def _full(conf, *, approvals=True, goal="study-goal"):
    ev = []

    def add(t, **kw):
        ev.append(dict(type=t, approach_index=kw.get("approach_index"), iteration=kw.get("iteration")))

    add("study-started")
    add("elicitation-completed")
    if goal:
        add(goal)
    add("approach-started", approach_index=0)
    for k in (1, 2, 3):
        add("recommendations-shown", approach_index=0, iteration=k)
    if approvals:
        for k in (1, 2, 3, 4):
            add("preferences-approved", approach_index=0, iteration=k)
    add("approach-complete", approach_index=0)
    add("approach-questionnaire", approach_index=0)
    add("final-questionnaire")
    add("study-complete")
    for i, e in enumerate(ev, start=1):
        e["seq"] = i
    return ev


def test_completeness_owes_a_confirmed_selection_on_every_list_and_one_study_goal():
    conf = _one_approach_conf()
    assert completeness.evaluate(conf, _full(conf))["complete"]
    lost = completeness.evaluate(conf, _full(conf, approvals=False))
    assert lost["missing"] == ["approach 0 list %d: preferences-approved" % k for k in (1, 2, 3, 4)]
    no_goal = completeness.evaluate(conf, _full(conf, goal=None))
    assert no_goal["missing"] == ["study-goal"]
    # a goal per block is the earlier rule: goal_scope block owes goal-text per block, not the study goal
    block = _one_approach_conf(goal_scope="block", selection_scope="legacy")
    assert completeness.evaluate(block, _full(block, approvals=False, goal="goal-text"))["complete"] is False
    ev = _full(block, approvals=False, goal=None)
    assert completeness.evaluate(block, ev)["missing"] == ["approach 0: goal-text"]
    # legacy owes no confirmation of the starting list
    legacy = _one_approach_conf(selection_scope="legacy")
    assert "preferences-approved" not in " ".join(completeness.evaluate(legacy, _full(legacy, approvals=False))["missing"])
    # finishing early is off by default, so every block owes all its lists (iterations + 1 selections)
    assert normalize_study_config(conf)["allow_finish_early"] is False


# ---- the one study goal --------------------------------------------------------------------------------------------------


def _goal_env(tmp_path, monkeypatch, settings):
    app = make_app(tmp_path, settings=settings)
    from server.platform.participant_flow import routes as flow_routes
    from server.platform.shared import questionnaire_cache
    from server.plugins.steering.plugin import bp as steering_bp

    root = tmp_path / "root"
    shutil.copytree(REPO / "server" / "static" / "questionnairs", root / "static" / "questionnairs")
    monkeypatch.setattr(questionnaire_cache, "get_abs_project_root_path", lambda: root)
    monkeypatch.setattr(flow_routes, "get_abs_project_root_path", lambda: root)
    app.jinja_env.globals["csrf_token"] = lambda: "tok"
    app.register_blueprint(steering_bp)
    app.register_blueprint(flow_routes.bp)
    return app


@pytest.fixture()
def env(tmp_path, monkeypatch):
    app = _goal_env(tmp_path, monkeypatch, NEW)
    with app.app_context():
        pid = add_participation("u-ui")
        order, labels = part.assign_counterbalanced(db.session.get(Participation, pid), 3)
        client = app.test_client()
        with client.session_transaction() as s:
            s.update({"participation_id": pid, "user_study_id": 1, "user_study_guid": "g1", "approach_order": order,
                      "approach_order_logged": True, "approach_labels": labels, "current_phase": 0, "iteration": 1})
        yield app, pid, order, labels, client
        db.session.remove()


def test_the_study_goal_is_asked_once_before_the_first_block_and_written_once(env):
    app, pid, order, labels, client = env
    r = client.get("/sae_steering/steering")
    assert r.status_code == 302 and r.headers["Location"].endswith("/sae_steering/goal")  # nothing to steer without a goal
    page = client.get("/sae_steering/goal").get_data(as_text=True)
    assert "Your goal</h1>" in page and "You will keep this goal through the whole study" in page
    assert "in this part" not in page and "for this approach" not in page and "Part 1 of" not in page
    assert client.post("/sae_steering/goal", data={"goal": "  "}).status_code == 400
    assert "Please write your goal." in client.post("/sae_steering/goal", data={"goal": ""}).get_data(as_text=True)
    assert _events(pid, "study-goal") == []
    r = client.post("/sae_steering/goal", data={"goal": "A light comedy for <Friday>"})
    assert r.status_code == 302 and r.headers["Location"].endswith("/sae_steering/steering")
    (event,) = _events(pid, "study-goal")
    assert event.payload == {"text": "A light comedy for <Friday>", "field": "study-goal", "scope": "study"}
    assert event.approach_index is None
    assert _events(pid, "goal-text") == []  # goal-text keeps its meaning (a goal per block) and is not written
    # not asked again: not at the next block, not after a reload (the log still has it)
    for phase, iteration in ((0, 1), (1, 1), (2, 1)):
        with client.session_transaction() as s:
            s["current_phase"], s["iteration"] = phase, iteration
            s.pop("study_goal", None)
        assert client.get("/sae_steering/goal").headers["Location"].endswith("/sae_steering/steering")
    assert len(_events(pid, "study-goal")) == 1
    assert goals.study_goal_from_log(pid) == "A light comedy for <Friday>"


def test_every_block_questionnaire_shows_the_same_goal_with_the_label_your_goal(env):
    app, pid, order, labels, client = env
    client.post("/sae_steering/goal", data={"goal": "robots"})
    from server.plugins.steering.routes import study

    for phase in (0, 1, 2):
        with app.test_request_context("/"):
            from flask import session

            with client.session_transaction() as s:
                session.update(dict(s))
            study._set_approach_questionnaire_context(normalize_study_config(NEW), phase)
            ctx = dict(session["questionnaire_context"])
        assert ctx["GOAL"] == "robots" and ctx["GOAL_LABEL"] == "Your goal"
    html = (REPO / "server/static/questionnairs" / BLOCK_Q).read_text(encoding="utf-8")
    assert "%%GOAL_LABEL%%:" in html and "Your goal for %%APPROACH%%" not in html


def test_the_study_goal_is_free_text_withheld_from_an_anonymised_export_and_completeness_owes_it():
    out = redact_payload("study-goal", {"text": "my private goal", "field": "study-goal", "scope": "study"})
    assert out["text"] == WITHHELD and out["scope"] == "study"
    conf = normalize_study_config(NEW)
    assert "study-goal" in completeness.evaluate(conf, [{"type": "study-started", "approach_index": None,
                                                         "iteration": None, "seq": 1}])["missing"]
    assert not any(m.endswith("goal-text") for m in completeness.evaluate(conf, [])["missing"])


# ---- best and worst ------------------------------------------------------------------------------------------------------


LABELS = ["A", "B", "C"]


def _ranking_answers(order_best_first):
    """What the ranking grid posts for one order (best first) on every criterion."""
    out = {}
    for field in ranking.RANK_FIELDS:
        for place, label in enumerate(order_best_first, start=1):
            out[ranking.rank_field(field, label)] = str(place)
    return out


@pytest.mark.parametrize("order", list(itertools.permutations(LABELS)))
def test_the_order_rebuilt_from_best_and_worst_equals_what_a_ranking_writes(order):
    best, middle, worst = order
    answers = {}
    for field in ranking.RANK_FIELDS:
        answers[ranking.best_field(field)], answers[ranking.worst_field(field)] = best, worst
    ranks, problems, raw = ranking.read_best_worst(answers, LABELS)
    assert problems == []
    grid_ranks, grid_problems = ranking.read_ranks(_ranking_answers(order), LABELS)
    assert grid_problems == [] and ranks == grid_ranks  # the same ranks, label by label
    assert ranking.derived_rank_answers(ranks) == _ranking_answers(order)
    l2c = {"A": "s", "B": "t", "C": "c"}
    rc = ranking.ranks_to_conditions(ranks, l2c)
    assert rc == ranking.ranks_to_conditions(grid_ranks, l2c)
    conds = ["s", "t", "c"]
    assert ranking.pairwise_from_ranks(rc, conds) == ranking.pairwise_from_ranks(
        ranking.ranks_to_conditions(grid_ranks, l2c), conds)
    # valid for the analysis: every criterion holds the three conditions with the ranks 1, 2, 3 exactly once
    for field in ranking.RANK_FIELDS:
        assert sorted(rc[field].values()) == [1, 2, 3] and set(rc[field]) == set(conds)
    assert raw[ranking.RANK_FIELDS[0]] == {"best": best, "worst": worst}
    assert ranking.best_worst_conditions(raw, l2c)["r1_preference"] == {"best": l2c[best], "worst": l2c[worst]}


def test_best_worst_answers_that_are_not_an_order_are_refused():
    ok = {}
    for field in ranking.RANK_FIELDS:
        ok[ranking.best_field(field)], ok[ranking.worst_field(field)] = "A", "C"
    assert ranking.read_best_worst(ok, LABELS)[1] == []
    same = dict(ok, **{ranking.worst_field("r2_better_recs"): "A"})
    assert ranking.read_best_worst(same, LABELS)[1] == ["r2_better_recs: the same approach is chosen most and least"]
    no_second = {k: v for k, v in ok.items() if k != ranking.worst_field("r3_more_control")}
    assert ranking.read_best_worst(no_second, LABELS)[1] == ["r3_more_control: no valid second choice (the approach chosen least)"]
    unknown = dict(ok, **{ranking.best_field("r4_easier"): "Z"})
    assert "r4_easier: no valid first choice" in ranking.read_best_worst(unknown, LABELS)[1][0]
    assert ranking.read_best_worst(ok, ["A", "B"])[1] == ["best and worst need exactly three approaches"]
    assert ranking.is_best_worst_page(ok) and not ranking.is_best_worst_page(_ranking_answers("ABC"))
    assert ranking.is_ranking_page(_ranking_answers("ABC")) and not ranking.is_ranking_page(ok)


def test_the_best_worst_markup_asks_two_questions_per_criterion_and_is_keyboard_ready_and_escaped():
    html = ranking.render_best_worst_html(["B", "A", "C"])
    assert html.count("<fieldset") == 8 and html.count('class="form-group bw-question"') == 4
    for field, (best_q, worst_q) in ranking.BEST_WORST_QUESTIONS.items():
        assert best_q in html and worst_q in html
        assert re.findall(r'name="%s" value="([ABC])"' % ranking.best_field(field), html) == ["A", "B", "C"]
        assert re.findall(r'name="%s" value="([ABC])"' % ranking.worst_field(field), html) == ["A", "B", "C"]
    assert html.count('type="radio"') == 4 * 2 * 3 and html.count(" required") == 8  # both questions are required
    assert "Which approach did you prefer overall?" in html and "Which approach did you prefer the least?" in html
    assert re.search(r"<legend[^>]*>Which approach did you prefer overall\?</legend>", html)
    assert "rank" not in re.sub(r"<[^>]+>", " ", html).lower() or "ranking" in html.split(">", 1)[0]  # no rank is shown
    assert not re.search(r"\b(1st|2nd|3rd|place)\b", re.sub(r"<img[^>]*>", "", html))
    assert ranking.render_best_worst_html(["<x>"]).count("<x>") == 0
    assert ranking.render_comparison_html(["A", "B", "C"], "ranking") == ranking.render_ranking_html(["A", "B", "C"])
    assert ranking.render_comparison_html(["A", "B", "C"]) == ranking.render_best_worst_html(["A", "B", "C"])
    assert "role=\"alert\"" in ranking.render_best_worst_html(LABELS, error=ranking.BEST_WORST_MESSAGE)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_best_worst_page_script_parses_and_hides_the_chosen_approach_from_the_second_question(tmp_path):
    path = tmp_path / "bw.js"
    path.write_text(ranking._BW_JS, encoding="utf-8")
    assert subprocess.run(["node", "--check", str(path)], capture_output=True, timeout=30).returncode == 0
    assert '"' not in ranking._BW_JS  # it lives in an HTML attribute
    # run it against a tiny fake DOM: after the first choice the second question shows the two others only
    harness = """
    const mk = (value, checked) => ({value, checked, disabled: false, required: false, labelStyle: {display: ''},
        closest(sel) { return sel === 'label' ? {style: this.labelStyle} : null; }});
    const best = [mk('A', false), mk('B', true), mk('C', false)], worst = [mk('A', true), mk('B', false), mk('C', false)];
    const second = {style: {display: ''}, querySelectorAll: () => worst};
    const box = {querySelector: sel => sel === '.bw-best input:checked' ? best.find(i => i.checked) || null : second,
                 querySelectorAll: () => []};
    box.querySelector = sel => sel === '.bw-best input:checked' ? (best.find(i => i.checked) || null) : second;
    global.window = {};
    global.document = {querySelectorAll: () => [box], addEventListener: () => {}};
    %s
    console.log(JSON.stringify({display: second.style.display, hidden: worst.map(i => i.labelStyle.display),
        checked: worst.map(i => i.checked), disabled: worst.map(i => i.disabled)}));
    """ % ranking._BW_JS
    out = json.loads(subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=True).stdout)
    # best = B: the second question shows A and C only (B hidden and disabled); the earlier worst answer A stays
    assert out == {"display": "", "hidden": ["", "none", ""], "checked": [True, False, False],
                   "disabled": [False, True, False]}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_best_worst_script_waits_for_the_whole_page_when_its_image_loads_while_the_page_is_read():
    """Found on the real app (2026-12-27): the image that carries the script stands before the questions; when it loaded
    while the page was still being read, the script met a half-read question (TypeError) or none at all, and the second
    questions stayed visible with all three approaches. The first pass now waits for DOMContentLoaded."""
    harness = """
    const listeners = {}, mkBox = () => { const inputs = [{value: 'A'}, {value: 'B'}, {value: 'C'}],
        second = {style: {display: ''}, querySelectorAll: () => inputs};
        return {second, parsed: false, querySelector(sel) { return sel === '.bw-worst' && this.parsed ? second : null; }}; };
    const boxes = [mkBox(), mkBox()]; let inPage = 1;      // the first question is half read, the second not there yet
    global.window = {};
    global.document = {readyState: 'loading', querySelectorAll: () => boxes.slice(0, inPage),
        addEventListener: (type, fn) => { listeners[type] = fn; }};
    let error = null;
    try { %s } catch (e) { error = e.message; }
    inPage = 2; boxes.forEach(b => { b.parsed = true; }); document.readyState = 'interactive';
    if (listeners.DOMContentLoaded) listeners.DOMContentLoaded();
    console.log(JSON.stringify({error, display: boxes.map(b => b.second.style.display),
        disabled: boxes.map(b => b.second.querySelectorAll().every(i => i.disabled === true))}));
    """ % ranking._BW_JS
    out = json.loads(subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=True).stdout)
    assert out == {"error": None, "display": ["none", "none"], "disabled": [True, True]}


FORM_REST = {"final_questionnaire_data": "final_questionnaire_data", "csrf_token": "x", "know_author": "no",
             "h_purpose_text": "comparing three interfaces", "demo_age_band": "25-34", "demo_field": "cs_it",
             "demo_movie_familiarity": "4"}


def _bw(best, worst):
    """Form fields: per criterion the approach chosen most / least (labels)."""
    out = {}
    for field in ranking.RANK_FIELDS:
        b, w = (best[field], worst[field]) if isinstance(best, dict) else (best, worst)
        out[ranking.best_field(field)], out[ranking.worst_field(field)] = b, w
    return out


def test_a_best_worst_final_page_is_stored_as_the_same_rank_fields_a_ranking_writes(env):
    app, pid, order, labels, client = env
    l2c = {labels[i]: cond for i, cond in enumerate(["s", "t", "c"])}
    c2l = {v: k for k, v in l2c.items()}
    best = {"r1_preference": c2l["c"], "r2_better_recs": c2l["t"], "r3_more_control": c2l["s"], "r4_easier": c2l["c"]}
    worst = {"r1_preference": c2l["s"], "r2_better_recs": c2l["c"], "r3_more_control": c2l["c"], "r4_easier": c2l["t"]}
    r = client.post("/sae_steering/_complete-study", data=dict(FORM_REST, **_bw(best, worst)))
    assert r.status_code == 302 and "finish" in r.headers["Location"] and "rank_error" not in r.headers["Location"]
    (event,) = _events(pid, "final-questionnaire")
    p = event.payload
    assert p["comparison_format"] == "best_worst" and p["label_to_condition"] == l2c
    assert p["rank_conditions"] == {
        "r1_preference": {"c": 1, "t": 2, "s": 3}, "r2_better_recs": {"t": 1, "s": 2, "c": 3},
        "r3_more_control": {"s": 1, "t": 2, "c": 3}, "r4_easier": {"c": 1, "s": 2, "t": 3}}
    assert p["rank_pairwise"]["r1_preference"] == {"s_vs_t": "t", "s_vs_c": "c", "t_vs_c": "c"}
    assert p["best_worst_conditions"]["r3_more_control"] == {"best": "s", "worst": "c"}
    # the raw answers are kept beside the derived per-label ranks (the fields the ranking grid posted)
    assert p["answers"][ranking.best_field("r1_preference")] == c2l["c"]
    assert p["answers"][ranking.rank_field("r1_preference", c2l["c"])] == "1"
    assert p["answers"][ranking.rank_field("r1_preference", c2l["s"])] == "3"
    assert "forced_choice_conditions" not in p
    out = redact_payload("final-questionnaire", p)  # the anonymised export keeps the choices and the order
    assert out["rank_conditions"] == p["rank_conditions"] and out["answers"][ranking.best_field("r1_preference")] == c2l["c"]
    assert len(_events(pid, "study-complete")) == 1


@pytest.mark.parametrize("tamper", ["same", "missing_second", "missing_all"])
def test_a_tampered_best_worst_post_is_refused_and_nothing_is_stored(env, tamper):
    app, pid, order, labels, client = env
    form = dict(FORM_REST)
    if tamper == "same":
        form.update(_bw("A", "B"))
        form[ranking.worst_field("r3_more_control")] = "A"  # the second answer equals the first
    elif tamper == "missing_second":
        form.update(_bw("A", "B"))
        del form[ranking.worst_field("r1_preference")]
    r = client.post("/sae_steering/_complete-study", data=form)
    assert r.status_code == 302 and "finish-user-study" in r.headers["Location"] and "rank_error=1" in r.headers["Location"]
    assert _events(pid, "final-questionnaire") == [] and _events(pid, "study-complete") == []
    (rejected,) = [e for e in _events(pid, "ui-event") if e.payload.get("action") == "final-ranking-rejected"]
    assert rejected.payload["format"] == "best_worst" and rejected.payload["problems"]
    again = client.get(r.headers["Location"])
    assert "hint_override=Please+answer+both+questions" in again.headers["Location"]


def test_the_final_page_offers_the_configured_format_and_the_hint(env, tmp_path):
    app, pid, order, labels, client = env
    r = client.get("/sae_steering/finish-user-study")
    page = client.get(r.headers["Location"]).get_data(as_text=True)
    assert "%%" not in page and 'class="ranking best-worst"' in page
    assert ranking.HINTS["best_worst"] in page and "Which approach did you prefer the least?" in page
    assert "ranking-table" not in page.split("<style>", 1)[-1].split("</style>")[0] or 'class="ranking-table"' not in page


def test_the_ranking_format_is_still_offered_behind_the_key(tmp_path, monkeypatch):
    app = _goal_env(tmp_path, monkeypatch, dict(NEW, final_comparison_format="ranking"))
    with app.app_context():
        pid = add_participation("u-rank")
        order, labels = part.assign_counterbalanced(db.session.get(Participation, pid), 3)
        client = app.test_client()
        with client.session_transaction() as s:
            s.update({"participation_id": pid, "user_study_id": 1, "user_study_guid": "g1", "approach_order": order,
                      "approach_order_logged": True, "approach_labels": labels, "current_phase": 2, "iteration": 4})
        page = client.get(client.get("/sae_steering/finish-user-study").headers["Location"]).get_data(as_text=True)
        assert 'class="ranking" id="ranking"' in page and ranking.HINTS["ranking"] in page and "bw-question" not in page
        db.session.remove()


# ---- the recall aid from the selections ------------------------------------------------------------------------------------


def test_the_recall_aid_is_built_from_the_movies_selected_in_each_block_with_the_round(tmp_path, monkeypatch):
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _three_way())
    try:
        # block 0 (S): round 1 ticks two movies and takes one back; round 2 ticks one; the final list one
        client = client_for(app, pid, phase=0, order=[0, 1, 2], iteration=1)
        _record_list(app, pid, 0, 1, CATALOGUE[:20])
        _click(client, CATALOGUE[3], 4)
        _click(client, CATALOGUE[5], 6)
        _click(client, CATALOGUE[3], 4, action="neutral")
        with client.session_transaction() as s:
            s["iteration"] = 2
        _record_list(app, pid, 0, 1, CATALOGUE[20:40])
        _click(client, CATALOGUE[22], 3)
        with client.session_transaction() as s:
            s["iteration"] = 4
        _record_list(app, pid, 0, 3, CATALOGUE[60:80])
        _click(client, CATALOGUE[61], 2)
        # block 1 (T): nothing selected; block 2 (C): one movie on the starting list
        client = client_for(app, pid, phase=2, order=[0, 1, 2], iteration=1)
        _record_list(app, pid, 2, 1, CATALOGUE[:20])
        _click(client, CATALOGUE[9], 10)
        got = recall.selected_movies(pid, 0)
        assert [(m["list_number"], m["title"], m["url"]) for m in got] == [
            (1, "Movie %d" % CATALOGUE[5], "https://img.example/%d.jpg" % CATALOGUE[5]),
            (2, "Movie %d" % CATALOGUE[22], "https://img.example/%d.jpg" % CATALOGUE[22]),
            (4, "Movie %d" % CATALOGUE[61], "https://img.example/%d.jpg" % CATALOGUE[61])]
        assert recall.selected_movies(pid, 1) == []
        assert [m["list_number"] for m in recall.selected_movies(pid, 2)] == [1]
        html = recall.render_selected_recall_html(
            [{"name": "Approach A", "selected": got}, {"name": "Approach B", "selected": []},
             {"name": "Approach C", "selected": recall.selected_movies(pid, 2)}], study_goal="a <b>quiet</b> film")
        assert html.count('class="goal-reminder"') == 1 and "a &lt;b&gt;quiet&lt;/b&gt; film" in html  # the goal once
        assert html.count('class="card mb-3 recall-block"') == 3
        assert "Round 1: Movie %d" % CATALOGUE[5] in html and "Round 2: Movie %d" % CATALOGUE[22] in html
        assert "Final list: Movie %d" % CATALOGUE[61] in html
        assert recall.NO_SELECTION in html and html.count(recall.NO_SELECTION) == 1
        # attribution by block: block A holds three posters, block C one
        blocks = html.split('class="card mb-3 recall-block"')[1:]
        assert [b.count('class="recall-thumb"') for b in blocks] == [3, 0, 1]
        assert "Movie %d" % CATALOGUE[3] not in html  # a tick taken back is not a selection
        assert "Movie %d" % CATALOGUE[70] not in html  # the final list's other movies are not shown
    finally:
        close(ctx)


def test_the_recall_aid_never_shows_the_final_recommendation_list_in_the_new_page(tmp_path, monkeypatch):
    app = _goal_env(tmp_path, monkeypatch, NEW)
    with app.app_context():
        pid = add_participation("u-recall")
        order, labels = part.assign_counterbalanced(db.session.get(Participation, pid), 3)
        client = app.test_client()
        with client.session_transaction() as s:
            s.update({"participation_id": pid, "user_study_id": 1, "user_study_guid": "g1", "approach_order": order,
                      "approach_order_logged": True, "approach_labels": labels, "current_phase": 2, "iteration": 4,
                      "study_goal": "one goal"})
        page = client.get(client.get("/sae_steering/finish-user-study").headers["Location"]).get_data(as_text=True)
        assert page.count('class="goal-reminder"') == 1 and "one goal" in page
        assert page.count(recall.NO_SELECTION) == 3 and "(no list was shown)" not in page
        db.session.remove()


# ---- the history of marks (C) -------------------------------------------------------------------------------------------------


from tests.plugins.steering.test_condition_c_flow import BETA, _step, env as c_env  # noqa: E402,F401  (the toy SAE runtime)


def _commit_marks(client, rounds):
    with client.session_transaction() as s:
        s["example_marks"] = {"scope": "g1:2", "rounds": [{"iteration": i, "marks": m} for i, m in rounds]}


def test_an_earlier_mark_can_be_taken_out_and_the_step_is_computed_from_what_remains(c_env):
    app, pid, calls, client, ss, art = c_env
    first = [CATALOGUE[0], CATALOGUE[1], CATALOGUE[2]]
    r1 = [{"movie_id": first[0], "direction": 1}, {"movie_id": first[1], "direction": -1}]
    r2 = [{"movie_id": CATALOGUE[22], "direction": 1}]
    from tests.plugins.steering.flow_env import show_first_list

    show_first_list(client, calls)
    with client.session_transaction() as s:
        s["iteration"] = 3
        s["last_shown_movies_per_phase"] = {"2": CATALOGUE[40:60]}
    _commit_marks(client, [(1, r1), (2, r2)])
    r = post(client, "/sae_steering/remove-example-mark",
             {"round": 1, "movie_id": first[1], "marks": [], "trigger": "history"})
    data = r.get_json()
    assert r.status_code == 200 and data["status"] == "ok" and data["removed"] is True
    assert [(m["round"], m["movie_id"], m["direction"]) for m in data["click_history"]] == [
        (1, first[0], 1), (2, CATALOGUE[22], 1)]
    assert all(m["title"] == "Movie %d" % m["movie_id"] for m in data["click_history"])
    # the bars and the norm of what would act come from the marks that remain
    assert data["pending_step_norm"] == pytest.approx(float(np.linalg.norm(
        _step(ss, art, [r1[0]]) + _step(ss, art, r2))))
    # the logged removal: example-mark, direction 0, trigger history, with the request it belonged to
    (mark,) = [e.payload for e in _events(pid, "example-mark")]
    assert (mark["movie_id"], mark["direction"], mark["previous"], mark["trigger"], mark["round"]) == (
        first[1], 0, -1, "history", 1)
    assert mark["marks_in_round"] == 1
    # nothing acts before the next request; then the one step is built from the marks in force
    adjust(client, example_marks=[])
    acting = np.asarray(calls[-2]["reranking_params"]["text_vector"]) * BETA
    assert np.allclose(acting, _step(ss, art, [r1[0]]) + _step(ss, art, r2), atol=1e-6)


def test_removing_a_mark_that_is_not_there_changes_nothing_and_logs_nothing(c_env):
    app, pid, calls, client, ss, art = c_env
    _commit_marks(client, [(1, [{"movie_id": CATALOGUE[0], "direction": 1}])])
    r = post(client, "/sae_steering/remove-example-mark", {"round": 1, "movie_id": CATALOGUE[5], "marks": []}).get_json()
    assert r["status"] == "ok" and r["removed"] is False and len(r["click_history"]) == 1
    r = post(client, "/sae_steering/remove-example-mark", {"round": 9, "movie_id": CATALOGUE[0], "marks": []}).get_json()
    assert r["removed"] is False and _events(pid, "example-mark") == []
    assert post(client, "/sae_steering/remove-example-mark", {"round": "x", "movie_id": 1}).status_code == 400


def test_the_history_edit_is_refused_for_the_other_conditions_and_when_the_study_does_not_allow_it(tmp_path, monkeypatch):
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _three_way())
    try:
        client = client_for(app, pid, phase=0, order=[0, 1, 2])  # S
        r = post(client, "/sae_steering/remove-example-mark", {"round": 1, "movie_id": CATALOGUE[0], "marks": []})
        assert r.status_code == 400  # marks belong to the click condition only
    finally:
        close(ctx)
    sub = tmp_path / "off"
    sub.mkdir()
    app, pid, calls, ctx = make_flow(sub, monkeypatch, _three_way(click_history_editable=False))
    try:
        client = client_for(app, pid, phase=2, order=[0, 1, 2])
        _commit_marks(client, [(1, [{"movie_id": CATALOGUE[0], "direction": 1}])])
        r = post(client, "/sae_steering/remove-example-mark", {"round": 1, "movie_id": CATALOGUE[0], "marks": []})
        assert r.status_code == 403 and r.get_json()["status"] == "error"
        with client.session_transaction() as s:
            assert s["example_marks"]["rounds"][0]["marks"]  # untouched
    finally:
        close(ctx)


# ---- the rest of the additive log -------------------------------------------------------------------------------------------


def test_study_started_names_the_page_version_and_approach_complete_the_starting_selection(tmp_path, monkeypatch):
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _three_way())
    try:
        client = client_for(app, pid, phase=0, order=[0, 1, 2], iteration=1)
        _unconfirmed(client, 1)
        _record_list(app, pid, 0, 1, CATALOGUE[:20])
        _select_step(client, [CATALOGUE[6], CATALOGUE[2]])
        (started,) = _events(pid, "study-started")
        assert started.payload["ui_version"] == "study-ui-2026-12-11"
        from server.plugins.steering.routes.study import _starting_selection_fields

        assert _starting_selection_fields(pid, 0) == {"starting_liked_count": 2,
                                                       "starting_liked_movie_ids": sorted([CATALOGUE[6], CATALOGUE[2]])}
        assert _starting_selection_fields(pid, 1) == {}  # a block whose starting list was never confirmed
    finally:
        close(ctx)


def test_the_new_event_fields_are_in_the_schema_and_the_dictionary_lists_them():
    from server.platform.eventlog import schema

    expect = {"study-started": {"ui_version"}, "approach-complete": {"starting_liked_count", "starting_liked_movie_ids"},
              "preferences-approved": {"list_number", "selection_scope", "n_selected"},
              "movie-feedback": {"list_number", "selection_scope"}, "example-mark": {"round"},
              "final-questionnaire": {"comparison_format", "best_worst_conditions"}, "study-goal": {"text", "field", "scope"}}
    for name, fields in expect.items():
        etype = next(t for t in schema.all_types() if t.name == name)
        assert fields <= set(etype.fields), name
        assert all(not etype.fields[f].required for f in fields - {"text"}), name  # additive: never required
    text = (REPO / "docs/data-dictionary.md").read_text(encoding="utf-8")
    assert "`study-goal`" in text and "`list_number`" in text and "`best_worst_conditions`" in text


# ---- the questionnaire review document ------------------------------------------------------------------------------------


def test_the_questionnaire_review_is_written_whole_for_both_comparison_formats(tmp_path):
    out = tmp_path / "review.md"
    spec = importlib.util.spec_from_file_location("export_questionnaire", REPO / "qa/export_questionnaire.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    for needle in ("Informed consent", "choose the best and the worst approach", "Your goal", "Questionnaire for Approach A",
                   "Final questionnaire", "`best_worst`", "`ranking`", "Which approach did you prefer the least?",
                   "Rank the approaches by how much you preferred them overall.", "r4_easier_best", "r1_preference_A",
                   "Round 2: Example Movie Three", "You did not select a movie in this part.", "p_attention_check",
                   "demo_age_band", "comment_text", "## 5. Response formats", "PROPOSED, NOT APPROVED"):
        assert needle in text, needle
    assert "%%" not in text and "{{" not in text and "None" not in text.replace("None of", "")


def test_study_creation_refuses_each_bad_interface_key_with_its_message(tmp_path, monkeypatch):
    """The admin route refuses before it writes anything: a list size that does not fit the rows, an unknown scope."""
    from server.platform.admin import routes as admin_routes

    app = make_app(tmp_path)
    monkeypatch.setattr(admin_routes, "get_loaded_plugin_names", lambda: ["sae_steering"])
    view = admin_routes.create_user_study
    while hasattr(view, "__wrapped__"):  # the login check is tested in test_access_control
        view = view.__wrapped__
    with app.test_request_context("/create-user-study", method="POST", json={
            "parent_plugin": "sae_steering", "config": {"num_recommendations": 14, "grid_rows": 3}}):
        body, status = view()
        assert status == 400 and "multiple of 3" in body
    with app.test_request_context("/create-user-study", method="POST", json={
            "parent_plugin": "sae_steering", "config": {"num_recommendations": 21}}):
        body, status = view()
        assert status == 400 and "even" in body
    with app.test_request_context("/create-user-study", method="POST", json={
            "parent_plugin": "sae_steering", "config": {"goal_scope": "per_part", "selection_scope": "first"}}):
        body, status = view()
        assert status == 400 and "goal_scope" in body and "selection_scope" in body
    with app.app_context():
        from server.platform.persistence.base_models import UserStudy

        assert UserStudy.query.count() == 1  # only the seeded one


# ---- the review round of 2026-12-11 (protocol and logging) ----------------------------------------------------------------


def test_the_gate_trusts_the_servers_record_and_not_the_flag_in_the_request(tmp_path, monkeypatch):
    """A stale tab or a hand-made post that says "approved" must not skip the confirmation (every_list); legacy keeps the
    earlier rule (the body's flag, else the session's)."""
    for scope, refused in (("every_list", True), ("legacy", False)):
        sub = tmp_path / scope
        sub.mkdir()
        app, pid, calls, ctx = make_flow(sub, monkeypatch, _three_way(selection_scope=scope))
        try:
            client = client_for(app, pid, iteration=2)
            _unconfirmed(client, 2)
            body = {"adjustments": {"cluster_1": 0.5}, "interaction_mode": "cumulative", "liked_movies": [],
                    "preferences_approved": True, "excluded_movies": [], "suppressed_features": []}
            r = post(client, "/sae_steering/adjust-features", body).get_json()
            with client.session_transaction() as s:
                iteration = s["iteration"]
            if refused:
                assert r["status"] == "error" and "confirm" in r["message"] and iteration == 2
                assert _events(pid, "preferences-approved") == []
            else:
                assert r["status"] == "success" and iteration == 3
        finally:
            close(ctx)


def test_the_confirmation_of_the_list_on_screen_opens_the_gate_once(flow):
    app, pid, calls = flow
    client = client_for(app, pid, iteration=1)
    _unconfirmed(client, 1)
    body = {"adjustments": {"cluster_1": 0.5}, "interaction_mode": "cumulative", "liked_movies": [],
            "preferences_approved": False, "excluded_movies": [], "suppressed_features": []}
    assert post(client, "/sae_steering/adjust-features", body).get_json()["status"] == "error"
    assert post(client, "/sae_steering/approve-preferences", {"liked_movies": []}).status_code == 200
    assert post(client, "/sae_steering/adjust-features", body).get_json()["status"] == "success"
    # the list it made is not confirmed: the next request is refused again
    assert post(client, "/sae_steering/adjust-features", body).get_json()["status"] == "error"
    assert len(_events(pid, "preferences-approved")) == 1


def test_a_selection_on_a_later_list_counts_the_ticks_of_that_list_and_keeps_the_blocks_selection(flow):
    """The page sends the block's cumulative selection (liked_movies: final_liked_*) and the ticks of the list on screen
    (selected_on_list). n_selected and the restored ticks are the list's own."""
    app, pid, calls = flow
    client = client_for(app, pid, phase=0, iteration=2)
    _unconfirmed(client, 2)
    _record_list(app, pid, 0, 2, CATALOGUE[20:40])
    earlier, tick = CATALOGUE[3], CATALOGUE[22]
    _click(client, tick, 3)
    r = post(client, "/sae_steering/approve-preferences", {"liked_movies": [earlier, tick], "selected_on_list": [tick]})
    assert r.status_code == 200
    (approved,) = _events(pid, "preferences-approved", 0)
    assert approved.payload["n_selected"] == 1 and approved.payload["liked_movies"] == [earlier, tick]
    with client.session_transaction() as s:
        assert s["persistent_liked_by_phase"]["0"] == sorted([earlier, tick])  # final_liked_*: the cumulative selection
        assert s[selections.SESSION_KEY]["ids"] == [tick]
    # an older page (no selected_on_list): liked_movies are the ticks, as before
    _unconfirmed(client, 2)
    post(client, "/sae_steering/approve-preferences", {"liked_movies": [tick]})
    assert _events(pid, "preferences-approved", 0)[-1].payload["n_selected"] == 1


def test_a_click_made_on_another_list_is_refused_and_stores_nothing(flow):
    """Two tabs: list_number comes from the session, the round from the page. A mismatch is a stale tab."""
    app, pid, calls = flow
    client = client_for(app, pid, phase=0, iteration=2)
    _unconfirmed(client, 2)
    _record_list(app, pid, 0, 2, CATALOGUE[20:40])
    r = post(client, "/sae_steering/log-movie-feedback",
             {"movie_id": CATALOGUE[22], "action": "like", "iteration": 1, "rank": 3, "list_id": "recs-single"})
    assert r.status_code == 409 and r.get_json()["status"] == "stale"
    assert _events(pid, "movie-feedback") == []
    with client.session_transaction() as s:
        assert selections.SESSION_KEY not in s
    _click(client, CATALOGUE[22], 3)  # the page of the list on screen is accepted
    assert len(_events(pid, "movie-feedback")) == 1


def test_reset_leaves_a_monitoring_selection_alone_and_takes_it_back_only_under_legacy(tmp_path, monkeypatch):
    from server.plugins.steering.routes.steering import actions

    monkeypatch.setattr(actions, "update_elsa_seed_with_likes", lambda *a, **kw: None)  # legacy weight > 0 would need torch
    for scope, kept in (("every_list", True), ("legacy", False)):
        sub = tmp_path / scope
        sub.mkdir()
        app, pid, calls, ctx = make_flow(sub, monkeypatch, _three_way(selection_scope=scope))
        try:
            client = client_for(app, pid, phase=0, iteration=1)
            _unconfirmed(client, 1)
            _record_list(app, pid, 0, 1, CATALOGUE[:20])
            post(client, "/sae_steering/approve-preferences", {"liked_movies": [CATALOGUE[1], CATALOGUE[2]]})
            assert post(client, "/sae_steering/reset", {"scope": "all-features", "trigger": "manual-ui-reset"}).status_code == 200
            with client.session_transaction() as s:
                liked = (s.get("persistent_liked_by_phase") or {}).get("0", [])
            assert (sorted(liked) == sorted([CATALOGUE[1], CATALOGUE[2]])) is kept, (scope, liked)
        finally:
            close(ctx)


def test_the_history_edit_of_c_is_refused_outside_the_steer_step(c_env):
    app, pid, calls, client, ss, art = c_env
    _commit_marks(client, [(1, [{"movie_id": CATALOGUE[0], "direction": 1}])])
    for key, value in (("iteration_preferences_approved", False), ("iteration_locked_final", True)):
        with client.session_transaction() as s:
            s["iteration_preferences_approved"] = True
            s["iteration_locked_final"] = False
            s[key] = value
        r = post(client, "/sae_steering/remove-example-mark", {"round": 1, "movie_id": CATALOGUE[0], "marks": []})
        assert r.status_code == 409 and r.get_json()["status"] == "error", key
    assert _events(pid, "example-mark") == []
    with client.session_transaction() as s:  # the mark is still there
        assert s["example_marks"]["rounds"][0]["marks"]
