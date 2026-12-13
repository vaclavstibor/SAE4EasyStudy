"""Condition C ("clicks") through the real routes: marks on the list on screen, the step of each request, its
accumulation over the block, the reset, the events the analysis reads and the completeness rule. The SAE runtime is
a toy (test_latent_steering._steering with the flow's catalogue ids); everything else is the app. No torch."""

import sys
import types

import numpy as np
import pytest

from server.platform.eventlog.models import StudyEvent
from server.plugins.steering.recommendation import example_step as es
from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.service import completeness
from tests.plugins.steering.flow_env import CATALOGUE, adjust, client_for, close, make_flow, post, show_first_list
from tests.plugins.steering.test_latent_steering import _steering
from tests.plugins.steering.test_text_bridge import _artifact

BETA = 2.15  # DEFAULT_LATENT_CENTROID_BETA


def _settings():
    base = {"base": "elsa", "sae": "TopKSAE-1024", "selection_signal_weight": 0}
    return {
        "models": [
            {"id": "s", "name": "S", "steering_mode": "sliders", "enabled_modalities": ["sliders", "reset"], **base},
            {"id": "t", "name": "T", "steering_mode": "text", "enabled_modalities": ["text", "reset"], **base},
            {"id": "c", "name": "C", "steering_mode": "examples", "enabled_modalities": ["examples", "reset"],
             "example_step": {"act": "dense", "k": 3, "top_n": 2, "dictionary": "unit"}, **base},
        ],
        "comparison_mode": "sequential", "enable_comparison": True, "randomize_approach_order": False,
        "reranking_strategy": "latent-centroid", "num_iterations": 3, "num_recommendations": 20,
        "selection_signal_weight": 0,
    }


@pytest.fixture()
def env(tmp_path, monkeypatch):
    ss = _steering(n_items=len(CATALOGUE))
    art = _artifact(d_item=ss.items.shape[1], kernel=False)
    art.step_norm = 0.264525
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.steering, runtime.item_ids = ss, list(CATALOGUE)
    runtime.index_of = {m: i for i, m in enumerate(CATALOGUE)}
    runtime._text_bridge = (art, None)
    stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    stub.get_sae_recommender = lambda model_id=None: object()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(lr, "get_latent_runtime", lambda rec, model_id, catalogue=None: runtime)
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _settings())
    client = client_for(app, pid, phase=2, order=[0, 1, 2])  # block 3 is C
    yield app, pid, calls, client, ss, art
    close(ctx)


def _step(ss, art, marks):
    centre = ss.items.mean(axis=0)
    index_of = {m: i for i, m in enumerate(CATALOGUE)}
    return es.round_step(marks, ss.items, index_of, centre, art, {"act": "dense", "k": 3}, 0.264525)["step"]


def _events(pid, etype):
    return [e.payload for e in StudyEvent.query.filter_by(participation_id=pid, type=etype).order_by(StudyEvent.seq)]


def test_a_mark_is_logged_and_answers_the_bars_of_what_would_act(env):
    app, pid, calls, client, ss, art = env
    first = show_first_list(client, calls)
    r = post(client, "/sae_steering/example-mark", {"movie_id": first[0], "direction": 1, "previous": 0, "rank": 1,
                                                    "list_id": "recs-single", "marks": [{"movie_id": first[0], "direction": 1}]})
    data = r.get_json()
    assert r.status_code == 200 and data["status"] == "ok" and len(data["shown"]) == 2
    assert data["pending_step_norm"] == pytest.approx(0.264525)
    (mark,) = _events(pid, "example-mark")
    assert (mark["movie_id"], mark["direction"], mark["previous"], mark["trigger"], mark["marks_in_round"]) == (
        first[0], 1, 0, "click", 1)
    # only the list on screen can be marked, and the change must be in the marks sent
    bad = post(client, "/sae_steering/example-mark", {"movie_id": 999999, "direction": 1, "marks": []})
    assert bad.status_code == 400
    bad = post(client, "/sae_steering/example-mark", {"movie_id": first[1], "direction": -1, "marks": []})
    assert bad.status_code == 400
    assert len(_events(pid, "example-mark")) == 1


def test_marks_outside_the_click_block_are_refused(env):
    app, pid, calls, client, ss, art = env
    with client.session_transaction() as s:
        s["current_phase"] = 0  # the slider block
    show_first_list(client, calls)
    r = post(client, "/sae_steering/example-mark", {"movie_id": CATALOGUE[0], "direction": 1,
                                                    "marks": [{"movie_id": CATALOGUE[0], "direction": 1}]})
    assert r.status_code == 400


def test_each_request_adds_one_full_step_and_earlier_steps_keep_acting(env):
    app, pid, calls, client, ss, art = env
    first = show_first_list(client, calls)
    r1 = [{"movie_id": first[0], "direction": 1}, {"movie_id": first[3], "direction": -1}]
    d1 = adjust(client, example_marks=r1 + [{"movie_id": 424242, "direction": 1}])  # not on screen: ignored
    s1 = _step(ss, art, r1)
    assert np.allclose(np.asarray(calls[-2]["reranking_params"]["text_vector"]) * BETA, s1)
    assert "text_vector" not in calls[-1]["reranking_params"]  # R11: without this round's marks nothing acts
    assert d1["steering_changed"] is True and len(d1["example_shown"]) == 2
    assert d1["example_step_norm"] == pytest.approx(0.264525)
    second = [row["movie_idx"] for row in d1["recommendations"]]
    d2 = adjust(client, example_marks=[])  # no mark: the earlier step keeps acting, the page says nothing changed
    assert np.allclose(np.asarray(calls[-1]["reranking_params"]["text_vector"]) * BETA, s1)
    assert d2["steering_changed"] is False and d2["no_change_message"]
    third = [row["movie_idx"] for row in d2["recommendations"]]
    r3 = [{"movie_id": third[2], "direction": -1}]
    adjust(client, example_marks=r3)
    s3 = _step(ss, art, r3)
    assert np.allclose(np.asarray(calls[-2]["reranking_params"]["text_vector"]) * BETA, s1 + s3)
    assert np.allclose(np.asarray(calls[-1]["reranking_params"]["text_vector"]) * BETA, s1)  # the earlier step only
    assert calls[-1]["selected_movies"] == calls[-2]["selected_movies"]
    applied = _events(pid, "example-steering-applied")
    assert [(a["more_movie_ids"], a["less_movie_ids"], a["kind"], a["rounds"]) for a in applied] == [
        ([first[0]], [first[3]], "more-minus-less", 1), ([], [], "none", 2), ([], [third[2]], "all-minus-less", 3)]
    assert applied[0]["movie_ids"] == [first[0], first[3]]
    assert [a["step_norm"] for a in applied] == pytest.approx([0.264525, 0.0, 0.264525])
    assert applied[2]["total_step_norm"] == pytest.approx(float(np.linalg.norm(s1 + s3)))
    assert np.allclose(applied[0]["step"], np.round(s1, 6)) and applied[0]["act"] == "dense" and applied[0]["code"]
    shown = _events(pid, "recommendations-shown")
    assert [x["no_steering"] for x in shown] == [False, True, False]
    assert shown[1]["replaced_share"] == 0.0 and shown[1]["list_without_step"] == third
    for x in shown:  # the share is the part of the list not in the list without the change
        lst = [it["movie_id"] for it in x["items"]]
        assert x["replaced_share"] == round(sum(1 for m in lst if m not in set(x["list_without_step"])) / len(lst), 4)
    assert second and third


def test_reset_drops_the_blocks_marks(env):
    app, pid, calls, client, ss, art = env
    first = show_first_list(client, calls)
    adjust(client, example_marks=[{"movie_id": first[0], "direction": 1}])
    assert post(client, "/sae_steering/reset", {"scope": "all-features"}).get_json()["status"] == "ok"
    data = adjust(client, example_marks=[])
    assert "text_vector" not in calls[-2]["reranking_params"]  # nothing acts after the reset
    assert data["steering_changed"] is True  # the reset was a change
    # R11 after a reset: without the change, the marks acting at the previous list would still act
    assert np.allclose(np.asarray(calls[-1]["reranking_params"]["text_vector"]) * BETA,
                       _step(ss, art, [{"movie_id": first[0], "direction": 1}]))
    assert _events(pid, "example-steering-applied")[-1]["rounds"] == 1


def test_completeness_expects_the_applied_step_of_every_c_request():
    conf = dict(_settings(), selection_scope="legacy", goal_scope="block")  # the earlier rules (the new ones: test_study_ui_backend.py)
    events, seq = [], 0

    def add(t, ai=None, it=None, **kw):
        nonlocal seq
        seq += 1
        events.append({"type": t, "approach_index": ai, "iteration": it, "seq": seq, **kw})

    for t in ("study-started", "approach-order-assigned", "elicitation-completed"):
        add(t)
    for ai, mode in enumerate(("sliders", "text", "examples")):
        add("approach-started", ai, steering_mode=mode)
        for k in (1, 2, 3):
            add("recommendations-shown", ai, k)
            if mode == "examples" and k != 2:
                add("example-steering-applied", ai, k)
        add("approach-complete", ai)
    add("study-complete")
    verdict = completeness.evaluate(conf, events)
    assert verdict["missing"] == ["approach 2 iteration 2: example-steering-applied"]
    assert completeness.RULES_VERSION == 4  # 4: one study goal and a confirmed selection on every list (2026-12-11)
