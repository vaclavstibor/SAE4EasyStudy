"""Selections are an outcome, not a control (THREEWAY.md): at selection weight 0 no code path lets a selected
movie change the user vector, the seed genres or the example adjustments. A round without any steering: the next
list skips every movie already shown in the block and the page says why the list changed little.

Runs without torch (the recommender and the dataset are stubbed, tests/plugins/steering/flow_env.py)."""

import pytest

from server.plugins.steering.service import iteration_controller as ic
from server.plugins.steering.service import steering_state
from server.platform.eventlog.models import StudyEvent
from tests.plugins.steering.flow_env import adjust, client_for, close, make_flow, post, show_first_list


def _settings(weight, mode="sliders", **model_extra):
    model = {"id": "s", "name": "S", "base": "elsa", "sae": "TopKSAE-1024", "steering_mode": mode,
             "enabled_modalities": [mode, "reset"], "selection_signal_weight": weight, **model_extra}
    other = {"id": "t", "name": "T", "base": "elsa", "sae": "TopKSAE-1024", "steering_mode": "text",
             "enabled_modalities": ["text", "reset"], "selection_signal_weight": weight}
    # selection_scope "legacy" and allow_finish_early: the page before the redesign of 2026-12-11 (a selection feeds the
    # profile at a positive weight; no selection step on the starting list; "Finish with this list" is offered). The
    # new defaults are tested in test_study_ui_backend.py.
    return {"models": [model, other], "comparison_mode": "sequential", "enable_comparison": True,
            "randomize_approach_order": False, "reranking_strategy": "latent-centroid", "num_iterations": 3,
            "num_recommendations": 20, "selection_signal_weight": weight,
            "selection_scope": "legacy", "allow_finish_early": True}


@pytest.fixture()
def flow(tmp_path, monkeypatch):
    made = {}

    def build(settings):
        app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, settings)
        made["ctx"] = ctx
        return app, pid, calls

    yield build
    if "ctx" in made:
        close(made["ctx"])


def _seed_calls(monkeypatch):
    seen = []
    monkeypatch.setattr(ic, "update_elsa_seed_with_likes", lambda *a, **kw: seen.append((a, kw)))
    return seen


def test_at_weight_0_selections_leave_the_user_vector_unchanged(flow, monkeypatch):
    app, pid, calls = flow(_settings(0))
    seed_calls = _seed_calls(monkeypatch)
    client = client_for(app, pid)
    with client.session_transaction() as s:
        seed_before, genres_before = list(s["elsa_seed"]), list(s["seed_genres"])
    show_first_list(client, calls)
    for liked in ([100004], [100004, 100006], [100030]):  # even ids are Horror: a genre the seed lacks
        adjust(client, liked=liked, adjustments={"cluster_1": 0.5})
        with client.session_transaction() as s:
            assert s["elsa_seed"] == seed_before  # bit for bit: no recomputation, no rounding
            assert sorted(s["seed_genres"]) == sorted(genres_before)
            assert s["boosted_liked_ids"] == []
    assert seed_calls == []  # the seed update is never even called


def test_at_a_positive_weight_selections_do_feed_the_profile(flow, monkeypatch):
    """The control: with weight 0.25 the same requests reach the seed and the genres."""
    app, pid, calls = flow(_settings(0.25))
    seed_calls = _seed_calls(monkeypatch)
    client = client_for(app, pid)
    show_first_list(client, calls)
    adjust(client, liked=[100004])
    assert len(seed_calls) == 1 and seed_calls[0][1]["like_weight"] == 0.25 and seed_calls[0][0][0] == {100004}
    with client.session_transaction() as s:
        assert "Horror" in s["seed_genres"] and s["boosted_liked_ids"] == [100004]


def test_at_weight_0_selected_movies_are_never_used_as_examples(flow, monkeypatch):
    app, pid, calls = flow(_settings(0, use_selected_movies_as_examples=True))
    _seed_calls(monkeypatch)

    def refuse(name):
        raise AssertionError("the selections reached the %s modality" % name)

    monkeypatch.setattr(ic, "get_modality_strategy", refuse)
    client = client_for(app, pid)
    show_first_list(client, calls)
    adjust(client, liked=[100004, 100006])


def test_the_seed_update_itself_refuses_weight_0(app_with_request):
    from flask import session

    from server.plugins.steering.service.engine import update_elsa_seed_with_likes

    session["elsa_seed"] = [0.1234567891, 2.0]
    update_elsa_seed_with_likes({1, 2, 3}, "TopKSAE-1024", like_weight=0, like_cap=10)  # no torch needed
    update_elsa_seed_with_likes(set(), "TopKSAE-1024", like_weight=0.0, like_cap=10)
    assert session["elsa_seed"] == [0.1234567891, 2.0]


@pytest.fixture()
def app_with_request():
    from flask import Flask

    app = Flask("t")
    app.secret_key = "k"
    with app.test_request_context("/"):
        yield app


def test_reset_at_weight_0_leaves_the_seed_alone(flow, monkeypatch):
    from server.plugins.steering.routes.steering import actions

    app, pid, calls = flow(_settings(0))
    called = []
    monkeypatch.setattr(actions, "update_elsa_seed_with_likes", lambda *a, **kw: called.append(1))
    client = client_for(app, pid)
    with client.session_transaction() as s:
        seed_before = list(s["elsa_seed"])
    r = post(client, "/sae_steering/reset", {"scope": "all-features", "trigger": "manual-ui-reset"})
    assert r.get_json()["status"] == "ok" and called == []
    with client.session_transaction() as s:
        assert s["elsa_seed"] == seed_before


# ---- a round without steering ------------------------------------------------------------------------


def test_a_round_without_change_says_why_and_skips_every_shown_movie(flow, monkeypatch):
    app, pid, calls = flow(_settings(0))
    _seed_calls(monkeypatch)
    client = client_for(app, pid)
    lists = [show_first_list(client, calls)]
    flags, actual, without = [], [], []
    for adjustments in ({}, {"cluster_2": 0.5}, {}):
        n = len(calls)
        data = adjust(client, liked=[lists[-1][0]], adjustments=adjustments)
        actual.append(calls[n])  # the list shown; a changed round also asks for the list without its change
        without.append(calls[n + 1] if len(calls) > n + 1 else None)
        flags.append((data["steering_changed"], data.get("no_change_message")))
        lists.append([row["movie_idx"] for row in data["recommendations"]])
    assert flags[0] == (False, steering_state.NO_CHANGE_MESSAGE)  # nothing moved since the first list
    assert flags[1] == (True, None)
    assert flags[2] == (False, steering_state.NO_CHANGE_MESSAGE)  # the slider stays where it was: no change
    # every list skips every movie shown before in the block (also without any steering)
    for i in range(1, len(lists)):
        before = {m for lst in lists[:i] for m in lst}
        assert before <= set(actual[i - 1]["selected_movies"])
        assert not before & set(lists[i]) and len(lists[i]) == 20
    events = StudyEvent.query.filter_by(participation_id=pid, type="feature-adjustment").order_by(StudyEvent.seq).all()
    assert [e.payload["steering_changed"] for e in events] == [False, True, False]
    # R11: the list without the round's change has the same exclusions and the previous slider values (none)
    assert without[0] is None and without[2] is None
    assert without[1]["selected_movies"] == actual[1]["selected_movies"] and without[1]["feature_adjustments"] == {}
    shown = [e.payload for e in StudyEvent.query.filter_by(participation_id=pid, type="recommendations-shown")
             .order_by(StudyEvent.seq)]
    # the stub shifts a steered list by 10 x |step|: the slider (+0.5 x gain 2 = 1.0) replaces 10 of 20 movies
    assert [x["replaced_share"] for x in shown] == [0.0, 0.5, 0.0]
    assert shown[0]["list_without_step"] == lists[1] and shown[2]["list_without_step"] == lists[3]
    assert len(set(shown[1]["list_without_step"]) & set(lists[2])) == 10
    assert "It only shows movies you have not seen yet in this approach." in steering_state.NO_CHANGE_MESSAGE


def test_a_text_request_in_force_that_stays_is_no_change_and_a_new_one_is(flow, monkeypatch):
    app, pid, calls = flow(_settings(0))
    _seed_calls(monkeypatch)
    monkeypatch.setattr(ic, "_with_text_vector",  # like the real one: no request, no vector
                        lambda params, conf, model_cfg, query: dict(params, text_vector=[len(query)]) if query else params)
    client = client_for(app, pid, phase=1)  # block 2 = the text approach

    def request_in_force(query):
        with client.session_transaction() as s:
            s["last_text_steering"] = {"scope": "g1:1", "query": query, "adjustments": {}}

    show_first_list(client, calls)
    request_in_force("dark thrillers")
    assert adjust(client)["steering_changed"] is True
    assert "text_vector" not in calls[-1]["reranking_params"]  # without the change: no request acted before
    assert adjust(client)["steering_changed"] is False  # the same request still in force
    request_in_force("more romance")
    assert adjust(client)["steering_changed"] is True
    assert calls[-2]["reranking_params"]["text_vector"] == [len("more romance")]  # the list shown
    assert calls[-1]["reranking_params"]["text_vector"] == [len("dark thrillers")]  # the request acting before


def test_the_page_has_no_line_for_a_round_without_change():
    """Specification section 1: the no-change note is removed from the frame. The server still sends the message (for the log and the
    export); the page does not show it."""
    from tests.plugins.steering.test_interface_js_logic import SRC

    assert 'id="no-change-note"' not in SRC and "no_change_message" not in SRC and "showNoChangeNote" not in SRC

