"""Exposure logging (author, 2026-12-13): every slider offered to a participant is logged, moved or not.

"Log every slider feature offered to a participant, including those that the participant never modifies. For each
recommendation round, record the displayed feature IDs, labels, display order and catalogue version." The record is the
event ``sliders-shown``; the hits of a ``feature-search`` are the sliders offered by a search.

What is pinned, through the application's own page builder, routes and audit (no torch: the lists and the selection
are stubs, the names are the real catalogue file):

  * the first screen of a block: one record with the 16 sliders in display order, each with its control id, SAE
    feature, label as shown, plain name and status, and the catalogue's file and SHA-256; a page built again is a
    "reload";
  * every later list: the grid the page now holds without the sliders that act, and those sliders as kept in Previous
    adjustments (with the value, and "search" when they came from the search results); a slider put back to 0 is no
    longer kept; the block's final list hides the steering panel and lists no control;
  * the text and the example block write no record;
  * the earlier grouped catalogue: a control lists its member features;
  * the page's own search is logged with its result cards in display order;
  * from the export alone (qa/check_event_export.py) every list of the slider block has its record and every slider
    moved was offered by a screen or a search; the check fails when a record is missing or a slider was never offered;
  * the selection of sliders does not change when the caller asks why each slider was chosen;
  * the admin pages word the record ("16 sliders offered").
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from server.platform.eventlog import export
from server.platform.eventlog.models import StudyEvent
from server.plugins.steering.recommendation import semantic_registry as reg
from server.plugins.steering.results import steps
from tests.plugins.steering import slider_pool_env as pool_env
from tests.plugins.steering.flow_env import CATALOGUE, Loader, adjust, client_for, close, make_flow, post

_spec = importlib.util.spec_from_file_location(
    "check_event_export_exposure", Path(__file__).resolve().parents[3] / "qa" / "check_event_export.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

MODEL = pool_env.MODEL_ID
CATALOGUE_FILE = pool_env.ROOT / "server/plugins/steering/slider_pools/intervention_aware_TopKSAE-1024.json"
STATE_KEYS = ("current_features", "cluster_map", "last_shown_movies_per_phase", "shown_sliders_per_phase")


def _settings(pool="intervention_aware"):
    base = {"sae": MODEL, "selection_signal_weight": 0}
    settings = {
        "models": [
            {"id": "s", "name": "S", "steering_mode": "sliders", "enabled_modalities": ["sliders", "reset"], **base},
            {"id": "t", "name": "T", "steering_mode": "text", "enabled_modalities": ["text", "reset"],
             "text_evidence": "text-bridge", **base},
            {"id": "c", "name": "C", "steering_mode": "examples", "enabled_modalities": ["examples", "reset"], **base},
        ],
        "comparison_mode": "sequential", "enable_comparison": True, "randomize_approach_order": False,
        "reranking_strategy": "latent-centroid", "num_sliders": 16, "num_iterations": 3, "num_recommendations": 20,
    }
    if pool:
        settings["slider_pool"] = pool
    return settings


def _slider(cluster):
    """A catalogue row as the selection hands it to the page (recommendation/features.py)."""
    return {"id": cluster["cluster_id"], "label": cluster["label"], "category": "latent",
            "description": cluster.get("description", ""), "member_ids": list(cluster["neuron_ids"]),
            "activation": 0.5, "movie_count": 10}


def _first_list(loader=None, selected_movies=(), feature_adjustments=None, model_config=None, k=20, **kw):
    taken = {int(m) for m in selected_movies or ()}
    rows = [{"movie_idx": m, "movie_id": m, "title": "Movie %d" % m, "url": "", "metadata": "Drama"}
            for m in CATALOGUE if m not in taken][:k]
    return {"recommendations": rows, "debug": {}}


@pytest.fixture()
def flow(tmp_path, monkeypatch):
    """``build(settings, registry=None)`` -> (app, pid): the flow of flow_env with a page builder that runs without
    torch. ``registry`` None = the real intervention-aware catalogue; a dict = that registry everywhere."""
    made = {}

    def build(settings, registry=None):
        from server.plugins.steering.service import audit
        from server.plugins.steering.service import session_controller as sc
        from server.plugins.utils import data_loading

        try:
            import torch  # noqa: F401
        except ImportError:
            fake_torch = types.ModuleType("torch")
            fake_torch.Tensor = type("Tensor", (), {})
            monkeypatch.setitem(sys.modules, "torch", fake_torch)

        class Recommender:
            item_embeddings = item_ids = item_features = None

            def load(self):
                return None

        stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
        stub.get_sae_recommender = lambda model_id=None, **kw: Recommender()
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
        app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, settings)
        made["ctx"] = ctx
        monkeypatch.setattr(data_loading, "load_ml_dataset", lambda *a, **kw: Loader())
        monkeypatch.setattr(sc, "generate_steered_recommendations_for_model", _first_list)
        if registry is None:
            monkeypatch.setattr(audit, "load_semantic_clusters", reg.load_semantic_clusters)  # the real names
        else:
            for mod in (audit, sc):
                monkeypatch.setattr(mod, "load_semantic_clusters", lambda model_id=None, catalogue=None: registry)
        return app, pid

    yield build
    if "ctx" in made:
        close(made["ctx"])


def _open_page(app, pid, monkeypatch, features, *, phase=0, extra=None):
    """Build the steering page of block ``phase`` as GET /sae_steering/steering does; returns the session after it."""
    from flask import session

    from server.plugins.steering.service import session_controller as sc

    monkeypatch.setattr(sc, "select_slider_features", lambda **kw: [dict(f) for f in features])
    with app.test_request_context("/"):
        session.update({"participation_id": pid, "user_study_id": 1, "user_study_guid": "g1", "current_phase": phase,
                        "approach_order": [0, 1, 2], "approach_order_logged": True, "iteration": 1,
                        "elicitation_selected_movies": [100301, 100303, 100305]})
        session.update(extra or {})
        sc.build_steering_page_context(lambda conf: (1280, 720, ""), lambda conf, i: False)
        return dict(session)


def _client(app, pid, state, phase=0):
    client = client_for(app, pid, phase=phase, order=[0, 1, 2])
    with client.session_transaction() as s:
        s.update({k: state[k] for k in STATE_KEYS if k in state})
    return client


def _shown(pid):
    rows = StudyEvent.query.filter_by(participation_id=pid, type="sliders-shown").order_by(StudyEvent.seq).all()
    return [dict(r.payload, _iteration=r.iteration, _approach=r.approach_index) for r in rows]


def _exported():
    zf = export.build_export("g1")
    return [json.loads(line) for line in zf["events.jsonl"].decode().splitlines() if line]


def _ids(payload, place):
    return [c["control_id"] for c in payload["controls"] if c["place"] == place]


@pytest.fixture()
def catalogue():
    return reg.load_semantic_clusters(MODEL, "intervention_aware")


def _walk(flow, monkeypatch, catalogue):
    """One participant in the slider block: the first screen, a list after two sliders were moved (one of them found by
    the search), a list after a round without change, the final list; then the text and the example block's pages.
    Returns (pid, first screen, second grid, the search slider)."""
    from server.plugins.steering.service import iteration_controller as ic

    app, pid = flow(_settings())
    clusters = catalogue["clusters"]
    first = [_slider(c) for c in clusters[:16]]
    second = [_slider(c) for c in clusters[14:30]]  # two sliders stay, fourteen are new
    found = _slider(clusters[100])                 # a slider the first screen does not hold: it comes from the search

    def refresh(current_features=None, sources=None, **kw):
        if sources is not None:  # the selection says why: ten from the profile of the last list, six from the global list
            sources.update({f["id"]: "profile" if i < 10 else "global-fill" for i, f in enumerate(second)})
        return [dict(f) for f in second]

    monkeypatch.setattr(ic, "compute_updated_sliders", refresh)
    state = _open_page(app, pid, monkeypatch, first)
    client = _client(app, pid, state)
    logged = post(client, "/sae_steering/log-feature-search", {
        "query": "war", "result_ids": [found["id"], first[3]["id"], "feature_999999", "cluster_1"], "visible": 2})
    assert logged.status_code == 200 and logged.get_json() == {"status": "ok", "hits": 2}  # unknown ids are dropped
    moved, back = first[0]["id"], first[1]["id"]
    adjust(client, adjustments={moved: 0.5, back: -0.25, found["id"]: 0.75}, control_state=[
        {"id": moved, "label": first[0]["label"], "before": 0, "after": 0.5, "delta": 0.5, "source": "displayed"},
        {"id": back, "label": first[1]["label"], "before": 0, "after": -0.25, "delta": -0.25, "source": "displayed"},
        {"id": found["id"], "label": found["label"], "before": 0, "after": 0.75, "delta": 0.75, "source": "search",
         "search_query": "war"}])
    # round 2: one slider goes back to 0 in Previous adjustments, the others stay as they are
    adjust(client, adjustments={back: 0.25}, control_state=[
        {"id": moved, "label": first[0]["label"], "before": 0.5, "after": 0.5, "delta": 0, "source": "displayed"},
        {"id": back, "label": first[1]["label"], "before": -0.25, "after": 0, "delta": 0.25, "source": "displayed"},
        {"id": found["id"], "label": found["label"], "before": 0.75, "after": 0.75, "delta": 0, "source": "displayed"}])
    adjust(client)  # round 3: nothing changed; the list it gives is the block's final list
    for phase in (1, 2):  # T and C: their pages offer no slider by hand
        _open_page(app, pid, monkeypatch, first, phase=phase)
    return pid, first, second, found


# -- the first screen -----------------------------------------------------------------------------------------------------


def test_the_first_screen_logs_every_slider_with_its_feature_name_order_and_catalogue(flow, monkeypatch, catalogue):
    app, pid = flow(_settings())
    first = [_slider(c) for c in catalogue["clusters"][:16]]
    state = _open_page(app, pid, monkeypatch, first)
    assert [f["id"] for f in state["current_features"]] == [f["id"] for f in first]  # the selection is untouched
    (record,) = _shown(pid)
    assert (record["screen"], record["list_number"], record["panel_visible"]) == ("block-start", 1, True)
    assert (record["n_controls"], record["n_grid"], record["num_sliders"]) == (16, 16, 16)
    assert record["_iteration"] == 1 and record["_approach"] == 0
    names = catalogue["feature_names"]
    for position, (control, feature) in enumerate(zip(record["controls"], first), start=1):
        unit = feature["member_ids"][0]
        assert control == {
            "position": position, "place": "grid", "control_id": "feature_%d" % unit, "features": [unit], "feature": unit,
            "label": feature["label"], "name": names[unit]["name"], "name_status": "study_catalogue",
            "reason": "first-screen"}
    # the catalogue version, as study-started states it
    assert (record["slider_pool"], record["catalogue"], record["sae_model_id"]) == ("intervention_aware", "intervention_aware", MODEL)
    assert record["catalogue_file"] == CATALOGUE_FILE.name and record["catalogue_sha256"] == pool_env.sha256_file(CATALOGUE_FILE)
    assert (record["catalogue_controls"], record["named_features"]) == (456, 1023)
    assert record["selection_rule"] == "personalized_grouped_topk"
    # the record belongs to the list the page showed with it
    (lst,) = StudyEvent.query.filter_by(participation_id=pid, type="recommendations-shown").all()
    assert record["recommendation_set_id"] == lst.payload["recommendation_set_id"] and lst.payload["list_number"] == 1


def test_a_page_built_again_is_logged_as_a_reload(flow, monkeypatch, catalogue):
    app, pid = flow(_settings())
    first = [_slider(c) for c in catalogue["clusters"][:16]]
    _open_page(app, pid, monkeypatch, first)
    _open_page(app, pid, monkeypatch, first)
    one, two = _shown(pid)
    assert (one["screen"], one["list_number"]) == ("block-start", 1) and (two["screen"], two["list_number"]) == ("reload", 2)
    assert _ids(two, "grid") == [f["id"] for f in first]
    # a page built on the block's final list shows no steering panel: nothing is offered
    _open_page(app, pid, monkeypatch, first, extra={"iteration": 4, "iteration_locked_final": True})
    final = _shown(pid)[-1]
    assert (final["screen"], final["panel_visible"], final["controls"], final["n_controls"]) == ("reload", False, [], 0)


def test_a_page_built_again_drops_the_earlier_steering_of_every_interface_alike(flow, monkeypatch, catalogue):
    """A reload shows a list built without steering. Slider values, example marks and text requests of the block are
    all dropped, so that no interface keeps more of its earlier steering after a reload than another."""
    app, pid = flow(_settings())
    first = [_slider(c) for c in catalogue["clusters"][:16]]
    before = {
        "cumulative_adjustments": {str(first[0]["id"]): 1.0},
        "example_marks": {"scope": "any", "rounds": [[{"movie_id": 100301, "direction": 1}]]},
        "text_requests": {"scope": "any", "active": [{"query": "comedy", "sign": 1, "count": 1}],
                          "draft": {"text": "less horror", "clauses": [{"query": "horror", "sign": -1}]}, "shown": [{"id": 1}]},
    }
    for phase in (0, 1, 2):
        state = _open_page(app, pid, monkeypatch, first, phase=phase, extra=dict(before))
        assert state["cumulative_adjustments"] == {} and state["feature_adjustments"] == {}
        assert "example_marks" not in state and "text_requests" not in state


# -- the later screens ------------------------------------------------------------------------------------------------------


def test_every_later_list_logs_the_new_grid_and_the_sliders_that_stay_in_previous_adjustments(flow, monkeypatch, catalogue):
    pid, first, second, found = _walk(flow, monkeypatch, catalogue)
    records = [r for r in _shown(pid) if r["_approach"] == 0]
    assert [(r["screen"], r["list_number"], r["_iteration"], r["panel_visible"]) for r in records] == [
        ("block-start", 1, 1, True), ("list", 2, 1, True), ("list", 3, 2, True), ("list", 4, 3, False)]
    after_one, after_two, final = records[1:]
    # list 2: the new grid in display order, with why each slider is there; the three moved sliders are kept
    assert _ids(after_one, "grid") == [f["id"] for f in second]
    assert [c["position"] for c in after_one["controls"] if c["place"] == "grid"] == list(range(1, 17))
    assert [c["reason"] for c in after_one["controls"] if c["place"] == "grid"] == ["profile"] * 10 + ["global-fill"] * 6
    kept = [c for c in after_one["controls"] if c["place"] == "previous-adjustments"]
    assert [(c["position"], c["control_id"], c["value"], c["reason"], c["added_from"]) for c in kept] == [
        (1, first[0]["id"], 0.5, "kept-moved", "displayed"), (2, first[1]["id"], -0.25, "kept-moved", "displayed"),
        (3, found["id"], 0.75, "kept-moved", "search")]
    assert kept[2]["label"] == found["label"] and kept[2]["feature"] == found["member_ids"][0]
    assert kept[2]["name_status"] == "study_catalogue" and after_one["n_controls"] == 19 and after_one["n_grid"] == 16
    assert "selection_rule" not in after_one
    # list 3: the slider put back to 0 is no longer kept (and the server offers it no more in this block)
    assert _ids(after_two, "previous-adjustments") == [first[0]["id"], found["id"]]
    assert [c["added_from"] for c in after_two["controls"] if c["place"] == "previous-adjustments"] == ["displayed", "search"]
    assert _ids(after_two, "grid") == [f["id"] for f in second]
    # the final list: the page hides the steering panel, so nothing is on screen
    assert (final["controls"], final["n_controls"], final["n_grid"]) == ([], 0, 0)
    # every record names the list it came with
    lists = {e.payload["recommendation_set_id"]: e.payload["list_number"]
             for e in StudyEvent.query.filter_by(participation_id=pid, type="recommendations-shown").all()}
    assert [lists[r["recommendation_set_id"]] for r in records] == [1, 2, 3, 4]


def test_a_grid_the_server_keeps_is_logged_without_the_sliders_that_act(flow, monkeypatch, catalogue):
    """The server sends no new grid when the selection gives the same sliders: the page then takes the tiles of the
    sliders that act out of its grid, and the record says the same."""
    app, pid = flow(_settings())
    first = [_slider(c) for c in catalogue["clusters"][:16]]
    client = _client(app, pid, _open_page(app, pid, monkeypatch, first))  # flow_env's stub: the grid stays as it is
    data = adjust(client, adjustments={first[5]["id"]: 1.0})  # an older page: no control state sent
    assert "updated_features" not in data
    record = _shown(pid)[-1]
    assert _ids(record, "grid") == [f["id"] for f in first if f["id"] != first[5]["id"]]
    (kept,) = [c for c in record["controls"] if c["place"] == "previous-adjustments"]
    assert kept["control_id"] == first[5]["id"] and "value" not in kept and kept["added_from"] == "displayed"
    assert all("reason" not in c for c in record["controls"] if c["place"] == "grid")  # the stub gives no reason


def test_the_text_and_the_example_block_log_no_slider_screen(flow, monkeypatch, catalogue):
    pid, *_ = _walk(flow, monkeypatch, catalogue)
    assert {r["_approach"] for r in _shown(pid)} == {0}
    lists = StudyEvent.query.filter_by(participation_id=pid, type="recommendations-shown").all()
    assert {e.approach_index for e in lists} == {0, 1, 2}  # the other blocks did show their first list


# -- the earlier grouped catalogue ----------------------------------------------------------------------------------------------


def test_a_grouped_concept_lists_its_member_features(flow, monkeypatch):
    clusters = [{"cluster_id": "cluster_%d" % i, "label": "Concept %d" % i, "neuron_ids": [3 * i, 3 * i + 1], "support": 10}
                for i in range(20)]
    registry = {"clusters": clusters, "cluster_map": {c["cluster_id"]: c["neuron_ids"] for c in clusters}}
    app, pid = flow(_settings(pool=None), registry=registry)
    first = [_slider(c) for c in clusters[:16]]
    client = _client(app, pid, _open_page(app, pid, monkeypatch, first))
    record = _shown(pid)[-1]
    assert record["slider_pool"] == "all" and record["catalogue"] == "merged" and record["n_controls"] == 16
    assert record["controls"][2] == {"position": 3, "place": "grid", "control_id": "cluster_2", "features": [6, 7],
                                     "label": "Concept 2", "name": "Concept 2", "reason": "first-screen"}
    assert all("feature" not in c and "name_status" not in c for c in record["controls"])
    adjust(client, adjustments={"cluster_4": 0.5})
    (kept,) = [c for c in _shown(pid)[-1]["controls"] if c["place"] == "previous-adjustments"]
    assert (kept["control_id"], kept["features"], kept["label"]) == ("cluster_4", [12, 13], "Concept 4")
    assert check.check_exposure(_exported()) == []  # the export check holds for the grouped catalogue too


# -- the page's own search ---------------------------------------------------------------------------------------------------


def test_the_page_search_is_logged_with_its_result_cards_in_display_order(flow, monkeypatch, catalogue):
    pid, first, second, found = _walk(flow, monkeypatch, catalogue)
    (search,) = StudyEvent.query.filter_by(participation_id=pid, type="feature-search").all()
    payload = search.payload
    assert (payload["origin"], payload["visible"], payload["result_count"]) == ("page", 2, 2) and search.approach_index == 0
    names = catalogue["feature_names"]
    assert [(h["rank"], h["id"], h["label"], h["feature"], h["name_status"]) for h in payload["hits"]] == [
        (1, found["id"], found["label"], found["member_ids"][0], "study_catalogue"),
        (2, first[3]["id"], first[3]["label"], first[3]["member_ids"][0], "study_catalogue")]
    assert payload["hits"][0]["name"] == names[found["member_ids"][0]]["name"]
    # the anonymised export keeps the hits and withholds the words typed
    exported = next(e for e in _exported() if e["type"] == "feature-search")
    assert exported["payload"]["query"] != "war" and [h["id"] for h in exported["payload"]["hits"]] == [found["id"], first[3]["id"]]


def test_a_search_is_not_logged_where_no_slider_is_offered(flow, monkeypatch, catalogue):
    app, pid = flow(_settings())
    first = [_slider(c) for c in catalogue["clusters"][:16]]
    client = _client(app, pid, _open_page(app, pid, monkeypatch, first, phase=1), phase=1)  # the text block
    assert post(client, "/sae_steering/log-feature-search", {"query": "war", "result_ids": [first[0]["id"]]}).get_json() == {"status": "skip"}
    slider_block = _client(app, pid, _open_page(app, pid, monkeypatch, first))
    assert post(slider_block, "/sae_steering/log-feature-search", {"query": "w", "result_ids": []}).get_json() == {"status": "skip"}
    assert StudyEvent.query.filter_by(participation_id=pid, type="feature-search").count() == 0
    # a search that finds nothing is a search: logged with no hit
    assert post(slider_block, "/sae_steering/log-feature-search", {"query": "zzzq", "result_ids": [], "visible": 0}).get_json() == {
        "status": "ok", "hits": 0}
    (empty,) = StudyEvent.query.filter_by(participation_id=pid, type="feature-search").all()
    assert empty.payload["hits"] == [] and empty.payload["visible"] == 0 and empty.payload["origin"] == "page"


def test_the_page_reports_its_search_and_nothing_waits_for_the_answer():
    src = (pool_env.ROOT / "server/plugins/steering/templates/steering_interface.html").read_text(encoding="utf-8")
    assert src.count("ROUTES.logFeatureSearch") == 1 and 'url_for("sae_steering.log_feature_search")' in src
    call = src[src.index("fetch(ROUTES.logFeatureSearch"):]
    call = call[:call.index("}).catch(() => {});") + 20]
    assert "result_ids: data.map(f => f.id)" in call and "visible: Math.min(8, data.length)" in call
    assert "await" not in call and ".then(" not in call  # the page does not read the answer


# -- the export alone -----------------------------------------------------------------------------------------------------------


def test_the_export_alone_says_what_was_offered_by_screen_and_by_search(flow, monkeypatch, catalogue):
    pid, first, second, found = _walk(flow, monkeypatch, catalogue)
    events = _exported()
    assert check.check_exposure(events) == [] and check.check_feature_trace(events) == []
    offered = check.offered_sliders(events)[0]
    assert set(offered) == {f["id"] for f in first + second} | {found["id"]}
    assert offered[first[2]["id"]]["screens"] == [1] and not offered[first[2]["id"]]["searches"]   # offered once, never moved
    assert offered[first[0]["id"]]["screens"] == [1, 2, 3]                                          # moved: it stays on screen
    assert offered[found["id"]]["screens"] == [2, 3] and len(offered[found["id"]]["searches"]) == 1   # first offered by the search
    assert offered[first[3]["id"]]["screens"] == [1] and len(offered[first[3]["id"]]["searches"]) == 1
    never = catalogue["clusters"][200]["cluster_id"]
    assert never not in offered  # a slider of the catalogue that this participant was never offered


def test_the_export_check_fails_when_a_record_is_missing_or_a_slider_was_never_offered(flow, monkeypatch, catalogue):
    pid, first, second, found = _walk(flow, monkeypatch, catalogue)
    events = _exported()
    shown = [e for e in events if e["type"] == "sliders-shown"]
    without = [e for e in events if e is not shown[1]]
    assert any("has 4 lists and 3 sliders-shown" in p for p in check.check_exposure(without))
    assert any("list 2 has 0 sliders-shown" in p for p in check.check_exposure(without))
    # the search is not in the export: the slider it offered was moved without ever being offered
    no_search = [e for e in events if e["type"] != "feature-search"]
    (problem,) = check.check_exposure(no_search)
    assert "slider %s was moved" % found["id"] in problem and "never offered" in problem
    # a record that does not agree with itself, a record for a block without sliders, another catalogue
    broken = json.loads(json.dumps(events))
    first_shown = next(e for e in broken if e["type"] == "sliders-shown")
    first_shown["payload"]["controls"][4]["position"] = 9
    first_shown["payload"]["controls"][5].pop("feature")
    first_shown["payload"]["catalogue_sha256"] = "0" * 64
    stray = dict(json.loads(json.dumps(first_shown)), approach_index=1, seq=10 ** 6)
    problems = check.check_exposure(broken + [stray])
    for words in ("display order is not 1..16", "cannot be traced to its feature", "catalogue_sha256 is 0000",
                  "block 1 (text) offers no slider but has 1 sliders-shown"):
        assert any(words in p for p in problems), (words, problems)


def test_a_browser_walk_compares_the_records_with_what_it_saw(flow, monkeypatch, catalogue):
    """qa/walkthrough.py reads the grid and Previous adjustments from the page with every list and the result cards of
    its search; ``check_screens_seen`` / ``check_searches_seen`` hold them against the export."""
    pid, first, second, found = _walk(flow, monkeypatch, catalogue)
    events = _exported()
    ids = lambda rows: [f["id"] for f in rows]  # noqa: E731
    seen = [{"visible": True, "grid": ids(first), "kept": []},
            {"visible": True, "grid": ids(second), "kept": [first[0]["id"], first[1]["id"], found["id"]]},
            {"visible": True, "grid": ids(second), "kept": [first[0]["id"], found["id"]]},
            {"visible": False, "grid": [], "kept": []}]
    searches = [{"cards": [found["id"], first[3]["id"]]}]
    assert check.check_screens_seen(events, seen) == [] and check.check_searches_seen(events, searches) == []
    wrong = [dict(seen[0], grid=ids(first)[::-1])] + seen[1:3]
    problems = check.check_screens_seen(events, wrong)
    assert any("the walk saw 3 slider screens, the export has 4" in p for p in problems)
    assert any("screen 1" in p and "grid on the page" in p for p in problems)
    assert check.check_searches_seen(events, [{"cards": [first[3]["id"], found["id"]]}])  # another order: a problem


# -- the selection itself ---------------------------------------------------------------------------------------------------------


def test_asking_why_a_slider_was_chosen_does_not_change_the_selection(monkeypatch):
    from flask import Flask

    from server.plugins.steering.recommendation import features as F
    from server.plugins.steering.study_config import normalize_study_config

    registry = pool_env.synthetic_registry()
    pool_env.install(monkeypatch, codes=pool_env.synthetic_codes(), item_ids=pool_env.SYN_ITEMS, registry=registry,
                     labels=pool_env.synthetic_labels())
    app = Flask("exposure")
    app.config["SECRET_KEY"] = "k"
    model = {"sae": MODEL, "steering_mode": "sliders", "feature_selection_algorithm": "personalized_grouped_topk"}
    first = F.select_slider_features(selected_movies=pool_env.SYN_PICKS, conf=normalize_study_config({}),
                                     active_model_cfg=model, num_sliders=16)[:16]
    moved = [first[0]["id"]]
    for shown in (pool_env.SYN_LAST_SHOWN, pool_env.SYN_LAST_SHOWN[:1]):
        plain, state = pool_env.later_screen(app, current=first, moved=moved, last_shown=shown)
        why = {}
        asked, state_asked = pool_env.later_screen(app, current=first, moved=moved, last_shown=shown, sources=why)
        assert pool_env.canonical(asked) == pool_env.canonical(plain) and state_asked == state
        assert list(why) == [f["id"] for f in asked] and set(why.values()) <= {"profile", "global-fill"}
    assert "global-fill" in why.values()  # a list of one movie: the profile offers few new sliders, the global list fills


# -- the admin pages ----------------------------------------------------------------------------------------------------------------


def test_the_admin_pages_word_the_record(flow, monkeypatch, catalogue):
    from server.plugins.steering.results import activity, journey_builder
    from server.plugins.steering.results import participant_view as pv
    from server.plugins.steering.service import completeness

    pid, first, second, found = _walk(flow, monkeypatch, catalogue)
    live = StudyEvent.query.filter_by(participation_id=pid).order_by(StudyEvent.seq).all()
    rows = steps.steps([{c.name: getattr(r, c.name) for c in r.__table__.columns} for r in live], rounds=3)
    offered = [r for r in rows if r["type"] == "sliders-shown"]
    assert [(r["action"], r["object"], r["round"], r["final"]) for r in offered] == [
        ("sliders offered", "16 (block-start)", 1, False), ("sliders offered", "19 (list)", 2, False),
        ("sliders offered", "18 (list)", 3, False), ("sliders offered", "none", 4, True)]
    unit = first[0]["member_ids"][0]
    assert "feature %d" % unit in offered[0]["value"] and "kept in Previous adjustments [feature %d" % unit in offered[1]["value"]
    assert offered[3]["value"] == "the final list hides the steering panel"
    words = pv._Words(_settings(), [0, 1, 2], ["A", "B", "C"], "direct", {}, False, None)
    lines = [words(r, None) for r in offered]
    assert [line["text"] for line in lines] == ["16 sliders offered", "19 sliders offered", "18 sliders offered", "No slider on screen"]
    shown = first[0]["label"].replace(" · e.g. ", ", e.g. ")   # the record words a slider's example as the page's bars do
    assert "%s (feature %d)" % (shown, unit) in lines[0]["detail"]
    assert "kept in Previous adjustments: %s (feature %d)" % (shown, unit) in lines[1]["detail"]
    # the typed export's offline journey has a line for it; the dashboard's counts by modality do not count it
    line = journey_builder._summarize_event(
        {"event_type": "sliders-shown", "approach_index": 0, "approach_name": "S", "iteration": 1, "id": 1,
         "raw_payload": {"screen": "block-start", "list_number": 1, "panel_visible": True, "n_controls": 16, "n_grid": 16}},
        feature_adj_by_event={}, text_query_by_event={}, feature_search_by_event={}, movie_feedback_by_event={},
        example_by_event={}, reset_by_event={}, rec_set_by_id={})
    assert line == "Approach 1 (S) iter 1: 16 sliders offered (block-start, list 1)"
    from server.plugins.steering.persistence.models import SaeSteeringEvent

    envelopes = SaeSteeringEvent.query.filter_by(participation_id=pid, event_type="sliders-shown").all()
    assert len(envelopes) == 4 and all(e.modality is None for e in envelopes)
    # the block's activity counts are those of the actions: lists, list requests, searches
    block = activity.block_activity([e for e in live if e.source == "server" and e.approach_index == 0
                                     and e.type in activity.BLOCK_TYPES])
    assert block["lists"] == 4 and "sliders-shown" not in activity.BLOCK_TYPES
    assert completeness is not None
