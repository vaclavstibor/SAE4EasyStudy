"""Every participant action can be traced afterwards (author, 2026-12-13): which SAE feature, with which name, the
participant moved with a slider, a text request or "More like this" / "Less like this".

What is pinned, with the study's catalogue (456 features with intervention-aware names) and 567 other named features:

  * end to end, through the application's own routes and audit with a toy SAE runtime: a slider action, a text
    request, a removed clause, an example mark and an example step are exported; from the export ALONE
    (qa/check_event_export.py, no model, no recomputation) an analyst lists approach, round, kind, every feature
    (the decoder row as an integer) with its signed coefficient, the name as shown, the plain name and whether the
    feature is in the study catalogue, outside it (limited naming evidence) or unnamed; and the study's catalogue
    (slider_pool, catalogue, file, SHA-256, SAE);
  * the example step says in the data that it is not built from features (direct latent step);
  * the admin pages show the feature number, the name and the mark; the dashboard counts the features by status;
  * the participant sees "°" after a name outside the study catalogue (and one note line), never after an unnamed
    feature, and nothing for the earlier catalogues.

No torch: the runtime is a toy (as in test_condition_c_flow); the names are the real catalogue file.
"""

import json
import sys
import types

import numpy as np
import pytest

from server.platform.eventlog import export
from server.platform.eventlog.models import StudyEvent
from server.plugins.steering.recommendation import example_step as es  # noqa: F401
from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.recommendation import semantic_registry as reg
from server.plugins.steering.results import activity, steps
from tests.plugins.steering import slider_pool_env as pool_env
from tests.plugins.steering.flow_env import CATALOGUE, adjust, client_for, close, make_flow, post, show_first_list
from tests.plugins.steering.test_latent_steering import _steering
from tests.plugins.steering.test_text_bridge import N_ATOMS, _artifact, _table

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_event_export", Path(__file__).resolve().parents[3] / "qa" / "check_event_export.py")
trace = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trace)

MODEL = pool_env.MODEL_ID
FILE = json.loads((pool_env.ROOT / "server/plugins/steering/slider_pools/intervention_aware_TopKSAE-1024.json").read_text())
STUDY_UNITS = [r["unit"] for r in FILE["features"]]
OTHER_UNITS = sorted(int(u) for u in FILE["other_names"])
UNNAMED = sorted(set(range(1024)) - set(STUDY_UNITS) - set(OTHER_UNITS))
# the toy dictionary: atoms of the three kinds in turn (study catalogue, outside it, unnamed where there is one)
ATOM_UNITS = [u for trio in zip(STUDY_UNITS[:5], OTHER_UNITS[:5], (UNNAMED * 5)[:5]) for u in trio][:N_ATOMS]
SLIDER_UNITS = STUDY_UNITS[:3]


def _settings(pool="intervention_aware"):
    base = {"base": "elsa", "sae": MODEL, "selection_signal_weight": 0}
    return {
        "models": [
            {"id": "s", "name": "S", "steering_mode": "sliders", "enabled_modalities": ["sliders", "reset"], **base},
            {"id": "t", "name": "T", "steering_mode": "text", "enabled_modalities": ["text", "reset"],
             "text_evidence": "text-bridge",
             "text_bridge": {"form": "linear", "k": 4, "dictionary": "unit", "top_n": 4}, **base},
            {"id": "c", "name": "C", "steering_mode": "examples", "enabled_modalities": ["examples", "reset"],
             "example_step": {"act": "dense", "k": 4, "top_n": 4, "dictionary": "unit"}, **base},
        ],
        "comparison_mode": "sequential", "enable_comparison": True, "randomize_approach_order": False,
        "reranking_strategy": "latent-feature", "slider_step_norm": 0.1322625, "step_per_action": True, "num_sliders": 16,
        "num_iterations": 3, "num_recommendations": 20, "selection_signal_weight": 0, "slider_pool": pool,
    }


@pytest.fixture()
def env(tmp_path, monkeypatch):
    ss = _steering(n_items=len(CATALOGUE))
    art = _artifact(d_item=ss.items.shape[1], kernel=False)
    art.step_norm = 0.264525
    art.atom_ids = np.array(["unit_%d" % u for u in ATOM_UNITS])
    art.atom_labels = np.array(["old baseline label"] * len(ATOM_UNITS))
    registry = reg.load_semantic_clusters(MODEL, "intervention_aware")
    table = _table(art)
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.steering, runtime.item_ids = ss, list(CATALOGUE)
    runtime.index_of = {m: i for i, m in enumerate(CATALOGUE)}
    runtime._text_bridge = (art, None)
    runtime.catalogue, runtime.feature_names = "intervention_aware", registry["feature_names"]
    runtime.text_encoder, runtime.cluster_map = "fake-encoder", ss.cluster_map
    runtime._embed_fn = lambda texts, prefix: np.stack([table[t] for t in texts])
    stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    stub.get_sae_recommender = lambda model_id=None: object()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(lr, "get_latent_runtime", lambda rec, model_id, catalogue=None: runtime)
    monkeypatch.setattr(lr, "encoder_prefixes", lambda enc: ("", ""))
    from server.plugins.steering.modalities import text_grounded
    from server.plugins.steering.service import audit

    monkeypatch.setattr(text_grounded, "get_latent_runtime", lambda rec, model_id, catalogue=None: runtime)
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _settings())
    monkeypatch.setattr(audit, "load_semantic_clusters", reg.load_semantic_clusters)  # the real names, not the flow's toy registry
    yield app, pid, calls, registry
    close(ctx)


def _client(app, pid, phase, registry):
    client = client_for(app, pid, phase=phase, order=[0, 1, 2])
    with client.session_transaction() as s:
        s["cluster_map"] = registry["cluster_map"]
        s["iteration"] = 1
    return client


def _exported(pid):
    """The anonymised export of the study, as an analyst gets it: its events and nothing else."""
    zf = export.build_export("g1")
    return [json.loads(line) for line in zf["events.jsonl"].decode().splitlines() if line]


@pytest.fixture()
def walked(env):
    """One participant: a slider action in S, a text request, a removed clause and Get Recommendations in T, marks and
    Get Recommendations in C, and a concept search; returns the events of the export."""
    app, pid, calls, registry = env
    names = registry["feature_names"]
    s = _client(app, pid, 0, registry)
    show_first_list(s, calls)
    ids = ["feature_%d" % u for u in SLIDER_UNITS]
    got = s.get("/sae_steering/search-features?q=" + names[SLIDER_UNITS[0]]["label"][:5].lower())
    assert got.status_code == 200
    adjust(s, adjustments={ids[0]: 0.5, ids[1]: -0.25}, control_state=[
        {"id": ids[0], "label": names[SLIDER_UNITS[0]]["label"], "before": 0, "after": 0.5, "delta": 0.5, "source": "displayed"},
        {"id": ids[1], "label": names[SLIDER_UNITS[1]]["label"], "before": 0, "after": -0.25, "delta": -0.25, "source": "displayed"}])
    t = _client(app, pid, 1, registry)
    show_first_list(t, calls)
    assert post(t, "/sae_steering/parse-text-steering", {"query": "more space, less romance"}).status_code == 200
    adjust(t)
    gone = post(t, "/sae_steering/remove-text-clause", {"key": "romance"})
    assert gone.status_code == 200
    c = _client(app, pid, 2, registry)
    first = show_first_list(c, calls)
    for movie, direction in ((first[0], 1), (first[1], -1)):
        post(c, "/sae_steering/example-mark", {"movie_id": movie, "direction": direction, "previous": 0, "rank": 1,
                                               "list_id": "recs-single",
                                               "marks": [{"movie_id": first[0], "direction": 1}] + (
                                                   [{"movie_id": first[1], "direction": -1}] if direction < 0 else [])})
    adjust(c, example_marks=[{"movie_id": first[0], "direction": 1}, {"movie_id": first[1], "direction": -1}])
    return pid, _exported(pid)


def _by_kind(events):
    out = {}
    for a in trace.trace_actions(events):
        out.setdefault(a["kind"], []).append(a)
    return out


def test_the_export_alone_traces_every_action_to_its_features(walked):
    pid, events = walked
    assert trace.check_feature_trace(events) == []
    kinds = _by_kind(events)
    assert set(kinds) >= {"slider-step", "text-request", "text-clause-removed", "example-mark", "example-step", "feature-search"}
    # S: the features of the sliders, their signed values, the name as shown on the slider (with its example movie:
    # "slider_label"; a bar's text is "label") and the plain name
    (slider,) = kinds["slider-step"]
    names = reg.load_semantic_clusters(MODEL, "intervention_aware")["feature_names"]
    assert [(r["feature"], r["coef"], r["control_id"], r["shown_name"], r["name"], r["name_status"]) for r in slider["features"]] == [
        (SLIDER_UNITS[0], 0.5, "feature_%d" % SLIDER_UNITS[0], names[SLIDER_UNITS[0]]["slider_label"], names[SLIDER_UNITS[0]]["name"], "study_catalogue"),
        (SLIDER_UNITS[1], -0.25, "feature_%d" % SLIDER_UNITS[1], names[SLIDER_UNITS[1]]["slider_label"], names[SLIDER_UNITS[1]]["name"], "study_catalogue")]
    assert slider["approach_id"] == "s" and slider["round"] == 1 and {r["feature"] for r in slider["acting"]} == set(SLIDER_UNITS[:2])
    # T: every feature of the request's clauses, signed per clause, with the status of its name
    (text,) = kinds["text-request"]
    assert text["approach_id"] == "t" and {r["clause"] for r in text["features"]} == {0, 1}
    statuses = {r["name_status"] for r in text["features"]}
    assert statuses >= {"study_catalogue", "limited_evidence"}
    for r in text["features"]:
        info = names.get(r["feature"])
        assert r["shown_name"] == (info["label"] if info else "Feature %d (no name)" % r["feature"])
        assert r["name_status"] == reg.name_status(info) and r["feature"] in ATOM_UNITS
        assert (r["name"] is None) is (info is None)
    assert text["bars"] and all(b["feature"] in ATOM_UNITS for b in text["bars"])
    # C: the marks, the statement that the step is not built from features, and the features of the explanation bars
    (step,) = kinds["example-step"]
    assert step["approach_id"] == "c" and step["built_from_features"] is False and step["step_basis"] == "direct-latent"
    assert len(step["more"]) == 1 and len(step["less"]) == 1 and step["features"] and step["bars"]
    assert all(r["feature"] in ATOM_UNITS for r in step["features"] + step["bars"])
    assert [(m["movie_id"] is not None, m["direction"]) for m in kinds["example-mark"]] == [(True, 1), (True, -1)]
    assert all(m["features"] for m in kinds["example-mark"])
    # the search, and the removed clause (the bars of what acts after it)
    assert kinds["feature-search"][0]["features"][0]["feature"] in STUDY_UNITS
    removed = kinds["text-clause-removed"][0]
    assert removed["features"] is not None and len(removed["features"]) >= len(removed["bars"])
    raw = [e for e in events if e["type"] == "text-clause-removed"][0]["payload"]
    assert "code" in raw  # every feature of the state after the removal, not only its bars


def test_the_study_says_which_names_catalogue_it_used(walked):
    pid, events = walked
    ident = trace.study_identity(events)
    path = reg.slider_pool_path("intervention_aware", MODEL)
    import hashlib

    assert ident == {"sae_model_id": MODEL, "slider_pool": "intervention_aware", "catalogue": "intervention_aware",
                     "catalogue_file": "intervention_aware_%s.json" % MODEL,
                     "catalogue_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                     "catalogue_controls": 456, "named_features": 1023}
    starts = [e["payload"] for e in events if e["type"] == "approach-started"]
    assert len(starts) == 3 and all(p["catalogue_sha256"] == ident["catalogue_sha256"] and p["slider_pool"] == "intervention_aware"
                                    for p in starts)


def test_the_earlier_catalogue_gets_no_trace_keys_and_the_check_says_what_is_missing(tmp_path, monkeypatch):
    """A study with an earlier catalogue is logged as before (no feature rows); the check names what is missing."""
    ss = _steering(n_items=len(CATALOGUE))
    from server.plugins.steering.service import audit

    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, {**_settings("all"), "reranking_strategy": "latent-feature"})
    try:
        client = client_for(app, pid, phase=0, order=[0, 1, 2])
        show_first_list(client, calls)
        adjust(client, adjustments={"cluster_1": 0.5})
        (event,) = [e.payload for e in StudyEvent.query.filter_by(participation_id=pid, type="feature-adjustment")]
        assert "features" not in event and "acting_features" not in event
        started = StudyEvent.query.filter_by(participation_id=pid, type="study-started").one().payload
        assert started["slider_pool"] == "all" and started["catalogue"] == "merged"
        assert audit._feature_names({"slider_pool": "all"}, MODEL) is None
    finally:
        close(ctx)
    assert trace.check_feature_trace([]) and ss is not None


# -- the admin pages ---------------------------------------------------------------------------------------------


def test_the_step_by_step_lines_show_the_feature_number_the_name_and_the_mark(walked):
    pid, events = walked
    rows = [dict(e, server_ts=None, client_ts=None, client_seq=None, source=e["source"], seq=e["seq"]) for e in events]
    from server.platform.eventlog.models import StudyEvent as SE  # the pages read the live rows
    live = SE.query.filter_by(participation_id=pid).order_by(SE.seq).all()
    lines = steps.lines(steps.steps([{c.name: getattr(r, c.name) for c in r.__table__.columns} for r in live], rounds=3))
    text = "\n".join(lines)
    limited = next(r for r in trace.trace_actions(events) if r["kind"] == "text-request")["features"]
    outside = next(r for r in limited if r["name_status"] == "limited_evidence")
    assert "[feature %d °]" % outside["feature"] in text            # outside the study catalogue: the mark
    assert "[feature %d]" % SLIDER_UNITS[0] in text                      # a study-catalogue feature: the number only
    assert rows and "SAE features moved" in text


def test_the_dashboard_counts_the_features_used_by_where_their_name_stands(walked):
    pid, events = walked
    live = StudyEvent.query.filter_by(participation_id=pid, source="server").order_by(StudyEvent.seq).all()
    by_approach = {}
    for e in live:
        if e.approach_id:
            by_approach.setdefault(e.approach_id, []).append(e)
    counts = {a: activity.block_activity(evs) for a, evs in by_approach.items()}
    assert counts["s"]["feature_uses_study"] == 2 and "feature_uses_outside" not in counts["s"]   # two sliders moved
    assert counts["t"]["feature_uses_outside"] > 0 and counts["t"]["feature_uses_study"] > 0
    assert counts["c"].get("feature_uses_outside", 0) + counts["c"].get("feature_uses_study", 0) > 0
    tables = activity.concept_tables(live[0].study_id, [])
    rows = tables["t"]["rows"]
    assert all(isinstance(r["feature"], int) and r["name_status"] for r in rows)
    assert {r["name_status"] for r in rows} >= {"study_catalogue", "limited_evidence"}
    assert all(isinstance(r["feature"], int) for r in tables["s"]["rows"])


def test_a_participant_page_names_the_features_with_their_number(walked, env):
    """The researcher's participant page (results/participant_view.py) words a step with the feature number and the mark."""
    from server.plugins.steering.results import participant_view as pv

    pid, events = walked
    text_event = next(e for e in events if e["type"] == "text-steering-parsed")
    bars = [b for b in text_event["payload"]["shown"]]
    words = [pv._named(b) for b in bars]
    assert all("(feature %d)" % b["feature"] in w or b["name_status"] == "unnamed" for b, w in zip(bars, words))
    assert any(w.count("°") == 1 for b, w in zip(bars, words) if b["name_status"] == "limited_evidence")
    assert not any("°" in w for b, w in zip(bars, words) if b["name_status"] != "limited_evidence")
    assert pv._named({"label": "Old concept", "id": "cluster_3"}) == "Old concept"          # the earlier catalogues: as before


# -- what the participant sees --------------------------------------------------------------------------------------------


def test_the_bars_the_page_gets_carry_the_mark_for_a_name_outside_the_study_catalogue(walked):
    pid, events = walked
    text_event = next(e for e in events if e["type"] == "text-steering-parsed")
    for bar in text_event["payload"]["shown"]:
        assert ("evidence" in bar) is (bar["name_status"] == "limited_evidence")          # one decision, from the server
        assert bar.get("evidence", "limited") == "limited"
        if bar["name_status"] == "unnamed":
            assert bar["label"] == "Feature %d (no name)" % bar["feature"] and "evidence" not in bar


def test_one_server_helper_decides_the_mark_and_the_status():
    names = reg.load_semantic_clusters(MODEL, "intervention_aware")["feature_names"]
    study, other, none = STUDY_UNITS[0], OTHER_UNITS[0], UNNAMED[0]
    assert [reg.feature_trace(names, u)["name_status"] for u in (study, other, none)] == [
        "study_catalogue", "limited_evidence", "unnamed"]
    assert reg.feature_trace(names, none) == {"feature": none, "label": "Feature %d (no name)" % none, "name": None,
                                              "name_status": "unnamed"}
    assert reg.bar_trace_fields(reg.feature_trace(names, other))["evidence"] == "limited"
    assert "evidence" not in reg.bar_trace_fields(reg.feature_trace(names, study))
    assert "evidence" not in reg.bar_trace_fields(reg.feature_trace(names, none))
    assert reg.bar_trace_fields({"label": "Old concept", "coef": 1}) == {} and reg.feature_trace(None, 3) == {}
    ident = reg.catalogue_identity("intervention_aware", MODEL)
    assert (ident["catalogue_controls"], ident["named_features"], len(ident["catalogue_sha256"])) == (456, 1023, 64)
    assert reg.catalogue_identity("merged", "no-such-model")["catalogue_sha256"] is None


def test_the_data_dictionary_lists_the_trace_fields():
    from server.platform.eventlog import schema

    for etype, keys in (("feature-adjustment", {"features", "acting_features"}),
                        ("example-steering-applied", {"step_basis", "step_built_from_features"}),
                        ("study-started", {"catalogue", "catalogue_sha256", "slider_pool", "sae_model_id"}),
                        ("approach-started", {"catalogue", "catalogue_sha256", "slider_pool"}),
                        ("text-clause-removed", {"shown", "code"})):
        assert keys <= set(schema.get(etype).fields), etype


def test_the_results_page_has_the_feature_status_table_and_the_concept_rows_carry_the_number(walked):
    pid, events = walked
    page = (pool_env.ROOT / "server/plugins/steering/templates/sae_steering_results.html").read_text(encoding="utf-8")
    assert 'id="feature-status-body"' in page and "renderFeatureStatus(d)" in page and "conceptNameHtml(r)" in page
    assert "feature_uses_outside" in page and "limited_evidence" in page
    live = StudyEvent.query.filter_by(participation_id=pid, source="server").all()
    per = activity.per_condition(live[0].study_id, _settings()["models"], [])
    assert {"feature_uses_study", "feature_uses_outside", "feature_uses_unnamed"} <= set(per["t"])
    assert per["s"]["feature_uses_study"] == 2 and per["s"]["feature_uses_outside"] == 0
    assert per["t"]["feature_uses_outside"] > 0
