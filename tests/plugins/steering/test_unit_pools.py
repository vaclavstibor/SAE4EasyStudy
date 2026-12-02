"""The single-unit slider pools (study option ``slider_pool`` = "units_all" or "units_not_mixed"; 2026-12-02).

Pool C = every SAE unit as its own slider (1,024) with the names of the second naming round (the whole-set names),
pool B = the same without the units that round marked mixed (343). The data is slider_pools/units_TopKSAE-1024.json
(and the two pool files); "all" and "not_mixed" (the concept sliders, the old names) and the default are untouched.
One study uses one registry everywhere: the 16 shown sliders, the search, the pool check, the step, the bars of T and C,
the log, the export, the dashboard. Runs without torch.
"""

import json
import sys
import types

import numpy as np
import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog import export as export_mod  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.modalities import examples  # noqa: E402
from server.plugins.steering.modalities.sliders import compute_updated_sliders  # noqa: E402
from server.plugins.steering.persistence.models import SaeStudyRun  # noqa: E402
from server.plugins.steering.plugin import bp as steering_bp  # noqa: E402
from server.plugins.steering.recommendation import features as F  # noqa: E402
from server.plugins.steering.recommendation import latent_runtime as lr  # noqa: E402
from server.plugins.steering.recommendation import latent_steering as ls  # noqa: E402
from server.plugins.steering.recommendation import semantic_registry as sr  # noqa: E402
from server.plugins.steering.recommendation import text_bridge as tb  # noqa: E402
from server.plugins.steering.results import activity  # noqa: E402
from server.plugins.steering.service import audit  # noqa: E402
from server.plugins.steering.service import iteration_controller as ic  # noqa: E402
from server.plugins.steering.study_config import (  # noqa: E402
    get_reranking_settings,
    normalize_study_config,
    registry_kw,
    slider_pool_of,
    slider_registry_of,
)
from tests._minimal_app import make_app  # noqa: E402
from tests.plugins.steering import slider_pool_env as env  # noqa: E402
from tests.plugins.steering.flow_env import REGISTRY as FLOW_CONCEPTS  # noqa: E402
from tests.plugins.steering.flow_env import (  # noqa: E402
    Loader,
    client_for,
    close,
    make_flow,
    post,
    show_first_list,
)

MODEL = "TopKSAE-1024"
POOLS = env.ROOT / "server/plugins/steering/slider_pools"
UNITS = sr.load_unit_clusters(MODEL)
BY_ID = {c["cluster_id"]: c for c in UNITS["clusters"]}
NOT_MIXED = {c["cluster_id"] for c in UNITS["clusters"] if c["mark"] != "mixed"}
MIXED = set(BY_ID) - NOT_MIXED
UNIT_VALUES = ("units_all", "units_not_mixed")
SETTINGS = {
    "models": [
        {"id": "s", "name": "S", "sae": MODEL, "steering_mode": "sliders", "enabled_modalities": ["sliders", "reset"]},
        {"id": "t", "name": "T", "sae": MODEL, "steering_mode": "text", "enabled_modalities": ["text", "reset"],
         "text_evidence": "text-bridge"},
        {"id": "c", "name": "C", "sae": MODEL, "steering_mode": "examples", "enabled_modalities": ["examples", "reset"]},
    ],
    "comparison_mode": "sequential", "randomize_approach_order": False, "reranking_strategy": "latent-centroid",
    "num_iterations": 3, "num_recommendations": 20,
}
SLIDERS = {"sae": MODEL, "steering_mode": "sliders", "feature_selection_algorithm": "personalized_grouped_topk"}


@pytest.fixture()
def flask_app():
    from flask import Flask

    app = Flask("unit-pools")
    app.config["SECRET_KEY"] = "k"
    return app


def _ids(rows):
    return [str(r["id"]) for r in rows]


# ---- the data ----------------------------------------------------------------------------------------------------


def test_the_unit_registry_is_one_concept_per_unit_with_the_whole_set_names():
    clusters = UNITS["clusters"]
    assert len(clusters) == 1024
    assert [c["cluster_id"] for c in clusters] == ["unit_%d" % n for n in range(1024)]
    assert UNITS["cluster_map"] == {"unit_%d" % n: [n] for n in range(1024)}
    assert UNITS["neuron_to_cluster"] == {n: "unit_%d" % n for n in range(1024)}
    marks = [c["mark"] for c in clusters]
    assert {m: marks.count(m) for m in ("clear", "two parts", "mixed")} == {"clear": 320, "two parts": 23, "mixed": 681}
    assert len({c["label"] for c in clusters}) == 348  # the whole-set names repeat; nothing is renamed
    assert all(c["label"] and c["description"] for c in clusters)
    doc = json.loads((POOLS / ("units_%s.json" % MODEL)).read_text(encoding="utf-8"))
    assert doc["registry"] == "unit" and doc["model_id"] == MODEL and doc["marks"] == {"clear": 320, "two parts": 23, "mixed": 681}
    assert len(doc["source"]["files"]) == len(doc["source"]["sha256"]) == 4 and doc["made_by"].endswith("k_unit_registry_export.py")


@pytest.mark.parametrize("pool,size", [("units_all", 1024), ("units_not_mixed", 343)])
def test_the_registry_size_of_each_unit_pool(pool, size):
    ids = sr.load_slider_pool(pool, MODEL)
    assert len(ids) == size
    assert ids == (set(BY_ID) if pool == "units_all" else NOT_MIXED)
    assert not any(i.startswith("cluster_") for i in ids)  # never a concept id: the two registries cannot be confused


def test_the_concept_pools_are_unchanged():
    assert len(sr.load_slider_pool("not_mixed", MODEL)) == 224
    assert all(i.startswith("cluster_") for i in sr.load_slider_pool("not_mixed", MODEL))
    if (env.DATA / "semantic_merged_TopKSAE-1024.json").is_file():
        assert len(sr.load_semantic_clusters(MODEL)["clusters"]) == 668
        assert sr.load_semantic_clusters(MODEL, "concept") is sr.load_semantic_clusters(MODEL)


def test_a_damaged_unit_file_is_an_error_not_a_fall_back(tmp_path, monkeypatch):
    path = tmp_path / "units_TopKSAE-1024.json"
    doc = json.loads((POOLS / ("units_%s.json" % MODEL)).read_text(encoding="utf-8"))
    doc["clusters"][5]["neuron_ids"] = [6]  # unit_5 holds unit 6: not one unit per concept
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(sr, "units_path", lambda model_id=None: str(path))
    monkeypatch.setattr(sr, "UNIT_CLUSTERS_CACHE", {})
    with pytest.raises(RuntimeError, match="does not match"):
        sr.load_unit_clusters(MODEL)


# ---- the option --------------------------------------------------------------------------------------------------


def test_the_option_values_and_the_default():
    assert normalize_study_config({})["slider_pool"] == "all"
    for value in ("all", "not_mixed", "units_all", "units_not_mixed"):
        assert normalize_study_config({"slider_pool": value})["slider_pool"] == value
    assert normalize_study_config({"slider_pool": " Units_Not_Mixed "})["slider_pool"] == "units_not_mixed"
    assert normalize_study_config({"slider_pool": "units"})["slider_pool"] == "all"  # unknown -> the default
    assert [slider_registry_of(normalize_study_config({"slider_pool": v})) for v in ("all", "not_mixed")] == ["concept"] * 2
    assert [slider_registry_of(normalize_study_config({"slider_pool": v})) for v in UNIT_VALUES] == ["unit"] * 2
    assert registry_kw(normalize_study_config({})) == {} and registry_kw({"slider_pool": "units_all"}) == {"registry": "unit"}


@pytest.mark.parametrize("pool", UNIT_VALUES)
def test_only_the_approaches_with_sliders_get_a_pool_and_the_recommender_is_told_the_registry(pool):
    conf = normalize_study_config(dict(SETTINGS, slider_pool=pool))
    want = sr.load_slider_pool(pool, MODEL)
    assert [slider_pool_of(conf, m) for m in conf["models"]] == [want, None, None]  # S yes; T and C no
    for model in conf["models"]:
        _, params = get_reranking_settings(conf, model)
        assert params["slider_registry"] == "unit"
    for pool_off in ("all", "not_mixed"):  # a concept study's parameters are exactly what they were
        conf = normalize_study_config(dict(SETTINGS, slider_pool=pool_off))
        assert all("slider_registry" not in get_reranking_settings(conf, m)[1] for m in conf["models"])


# ---- the page: 16 sliders, the catalogue the search reads, /search-features ------------------------------------------


def _labels(seed=3):
    rng = np.random.default_rng(seed)
    return {n: {"activation_count": int(rng.integers(60, 500)), "selectivity": round(float(rng.uniform(0.35, 0.95)), 3)}
            for n in range(1024)}


def _page(monkeypatch, tmp_path, pool, queries=("comedy", "drama")):
    from flask import session

    from server.plugins.steering.service import session_controller as sc
    from server.plugins.utils import data_loading

    env.install(monkeypatch, codes=env.real_codes(), item_ids=env.REAL_ITEMS, labels=_labels())
    monkeypatch.setattr(data_loading, "load_ml_dataset", lambda *a, **kw: Loader())
    monkeypatch.setattr(sc, "generate_steered_recommendations_for_model", lambda **kw: {"recommendations": [], "debug": {}})
    app = make_app(tmp_path, settings=dict(SETTINGS, slider_pool=pool))
    app.register_blueprint(steering_bp)
    out = {}
    try:
        for phase in (0, 1, 2):
            with app.test_request_context("/"):
                session.update({"user_study_id": 1, "current_phase": phase, "approach_order": [0, 1, 2],
                                "elicitation_selected_movies": list(env.REAL_PICKS), "iteration": 1})
                ctx = sc.build_steering_page_context(lambda conf: (1280, 720, ""), lambda conf, i: False)
                cluster_map = dict(session["cluster_map"])
            client = app.test_client()
            with client.session_transaction() as s:
                s.update({"user_study_id": 1, "current_phase": phase, "approach_order": [0, 1, 2]})
            found = {q: client.get("/sae_steering/search-features?q=%s" % q).get_json() for q in queries}
            out[phase] = (ctx["features"], ctx["all_clusters_catalog"], found, cluster_map)
    finally:
        with app.app_context():
            db.session.remove()
    return out


@pytest.mark.parametrize("pool", UNIT_VALUES)
def test_s_offers_and_finds_only_pool_units_with_whole_set_names(pool, monkeypatch, tmp_path):
    want = sr.load_slider_pool(pool, MODEL)
    page = _page(monkeypatch, tmp_path, pool)
    features, catalog, found, cluster_map = page[0]
    # the selection rules are unchanged: with fewer than 16 units that pass them (selectivity, activity, at most two
    # sliders per word), fewer are shown; the units_all screen is full, the not-mixed one is not always
    assert (len(features) == 16 if pool == "units_all" else 8 <= len(features) <= 16) and set(_ids(features)) <= want
    assert all(f["label"] == BY_ID[f["id"]]["label"] and f["member_ids"] == BY_ID[f["id"]]["neuron_ids"] for f in features)
    assert len(catalog) == len(want) and set(_ids(catalog)) == want  # the catalogue the page's search reads
    assert cluster_map == UNITS["cluster_map"]  # what the slider values expand with: one unit per slider
    for q, rows in found.items():
        assert rows and set(_ids(rows)) <= want, q  # /search-features finds pool units only
        assert all(q in r["label"].lower() for r in rows)
    if pool == "units_not_mixed":
        assert not set(_ids(features)) & MIXED and not set(_ids(catalog)) & MIXED
    for phase in (1, 2):  # T and C: no slider pool, the page's own registry is the same one
        features, catalog, found, cluster_map = page[phase]
        assert len(catalog) == 1024 and cluster_map == UNITS["cluster_map"]


def test_the_concept_study_page_still_reads_the_concept_registry(monkeypatch, tmp_path):
    if not (env.DATA / "semantic_merged_TopKSAE-1024.json").is_file():
        pytest.skip("the registry data files are not present (gitignored)")
    page = _page(monkeypatch, tmp_path, "not_mixed")
    features, catalog, found, cluster_map = page[0]
    assert len(catalog) == 224 and all(i.startswith("cluster_") for i in _ids(features) + _ids(catalog))
    assert len(cluster_map) == 668


def test_a_moved_unit_is_not_offered_again_and_later_screens_stay_in_the_pool(monkeypatch, flask_app):
    env.install(monkeypatch, codes=env.real_codes(), item_ids=env.REAL_ITEMS, labels=_labels())
    pool = sr.load_slider_pool("units_not_mixed", MODEL)
    conf = normalize_study_config(dict(SETTINGS, slider_pool="units_not_mixed"))
    first = F.select_slider_features(selected_movies=env.REAL_PICKS, conf=conf, active_model_cfg=SLIDERS, num_sliders=16)[:16]
    moved = [first[0]["id"], first[1]["id"]]
    assert moved[0].startswith("unit_")
    out, state = env.later_screen(flask_app, current=first, moved=moved, last_shown=env.REAL_LAST_SHOWN, pool=pool,
                                  **registry_kw(conf))
    assert out and set(_ids(out)) <= pool and not set(moved) & set(_ids(out))
    assert sorted(state["steered"]) == sorted(moved)  # "unit_" ids count as moved (the "cluster_" prefix rule widened)
    assert all(f["label"] == BY_ID[f["id"]]["label"] for f in out)


# ---- the pool check and the step ---------------------------------------------------------------------------------


def _unit_flow(tmp_path, monkeypatch, pool):
    settings = {"models": [dict(SETTINGS["models"][0]), dict(SETTINGS["models"][1])], "comparison_mode": "sequential",
                "enable_comparison": True, "randomize_approach_order": False, "reranking_strategy": "latent-centroid",
                "num_iterations": 3, "num_recommendations": 20, "slider_pool": pool}
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, settings)
    # flow_env's audit registry is the concept one; a unit study's is the unit registry
    monkeypatch.setattr(audit, "load_semantic_clusters",
                        lambda model_id=None, registry="concept": UNITS if registry == "unit" else FLOW_CONCEPTS)
    return app, pid, calls, ctx


def _adjust(client, adjustments):
    body = {"adjustments": adjustments, "interaction_mode": "cumulative", "liked_movies": [],
            "preferences_approved": True, "excluded_movies": [], "suppressed_features": []}
    return post(client, "/sae_steering/adjust-features", body).get_json()


def _unit_client(app, pid):
    client = client_for(app, pid)
    with client.session_transaction() as s:
        s["cluster_map"] = UNITS["cluster_map"]  # what the page of a unit study stores
    return client


def test_a_unit_outside_the_pool_and_a_concept_id_cannot_be_moved(tmp_path, monkeypatch):
    app, pid, calls, ctx = _unit_flow(tmp_path, monkeypatch, "units_not_mixed")
    try:
        monkeypatch.setattr(ic, "compute_updated_sliders", lambda current_features=None, **kw: current_features)
        client = _unit_client(app, pid)
        show_first_list(client, calls)
        mixed, clear = sorted(MIXED)[0], sorted(NOT_MIXED)[0]
        for adjustments in ({mixed: 0.5}, {clear: 0.5, mixed: -0.5}, {"cluster_2": 0.5}, {"5": 0.5}):
            data = _adjust(client, adjustments)
            assert data["status"] == "error" and data["recommendations"] == [], adjustments
            outside = sorted(k for k in adjustments if k not in NOT_MIXED and abs(adjustments[k]) > 0.001)
            assert ", ".join(outside) in data["message"]
        assert calls == [] and StudyEvent.query.filter_by(type="feature-adjustment").count() == 0
        # the same unit under "units_all" is allowed (the whole registry is the pool), a concept id still is not
    finally:
        close(ctx)
    (tmp_path / "all").mkdir()
    app, pid, calls, ctx = _unit_flow(tmp_path / "all", monkeypatch, "units_all")
    try:
        monkeypatch.setattr(ic, "compute_updated_sliders", lambda current_features=None, **kw: current_features)
        client = _unit_client(app, pid)
        show_first_list(client, calls)
        assert _adjust(client, {"cluster_2": 0.5})["status"] == "error"
        assert _adjust(client, {mixed: 0.5})["status"] == "success"
    finally:
        close(ctx)


def test_a_moved_unit_steps_by_its_own_neuron_is_logged_with_its_name_and_exported(tmp_path, monkeypatch):
    app, pid, calls, ctx = _unit_flow(tmp_path, monkeypatch, "units_not_mixed")
    try:
        refreshes = []
        monkeypatch.setattr(ic, "compute_updated_sliders",
                            lambda current_features=None, **kw: refreshes.append(kw) or current_features)
        client = _unit_client(app, pid)
        show_first_list(client, calls)
        uid = sorted(NOT_MIXED, key=lambda i: int(i.split("_")[1]))[10]
        unit = BY_ID[uid]["neuron_ids"][0]
        data = _adjust(client, {uid: 0.5})
        assert data["status"] == "success"
        # the steered list (the second request is the same list without the step, for the log)
        assert calls[0]["feature_adjustments"] == {str(unit): 1.0}  # the unit's own neuron, 0.5 x the gain 2
        assert all(c["reranking_params"]["slider_registry"] == "unit" for c in calls)  # rank() reads the id as a unit
        assert refreshes[0]["registry"] == "unit" and refreshes[0]["pool"] == NOT_MIXED
        event = StudyEvent.query.filter_by(type="feature-adjustment").one()
        (detail,) = event.payload["cluster_details"]
        assert (detail["cluster_id"], detail["label"], detail["registry"], detail["mark"]) == (
            uid, BY_ID[uid]["label"], "unit", BY_ID[uid]["mark"])
        assert detail["neuron_ids"] == [unit] and event.payload["raw_cluster_adjustments"] == {uid: 0.5}
        assert SaeStudyRun.query.filter_by(participation_id=pid).one().config_snapshot["slider_pool"] == "units_not_mixed"
        files = export_mod.build_export("g1")
        import csv
        import io

        rows = list(csv.DictReader(io.StringIO(files["sae_study_run.csv"].decode("utf-8"))))
        assert [json.loads(r["config_snapshot"])["slider_pool"] for r in rows] == ["units_not_mixed"]
        assert any(uid in files[name].decode("utf-8") for name in files if name.endswith((".csv", ".jsonl", ".json")))
    finally:
        close(ctx)


def test_the_unit_registry_steps_by_the_units_own_centroid_the_concept_rule_on_one_unit():
    """rank() with registry "unit" reads neuron 5 as unit_5 (its own direction), the concept registry as the concept
    that holds it; the unit's step is the concept rule applied to a one-unit concept: its activation-weighted centroid
    minus the catalogue mean."""
    rng = np.random.default_rng(5)
    n_items, d, d_s = 60, 8, 1024
    items = rng.normal(size=(n_items, d))
    enc_w, enc_b = rng.normal(size=(d, d_s)), np.zeros(d_s)
    dec_w, dec_b = rng.normal(size=(d_s, d)), rng.normal(size=d) * 0.1
    codes = (rng.random((n_items, d_s)) < 0.03) * rng.random((n_items, d_s))
    concepts = {"cluster_0": [5, 6], "cluster_1": [7]}
    args = (items, enc_w, enc_b, dec_w, dec_b, 16, codes)
    rt = lr.LatentRuntime.__new__(lr.LatentRuntime)
    rt.model_id, rt.slider_scale, rt._lock = MODEL, 2.0, __import__("threading").Lock()
    rt._steering_args, rt._unit_steering = args, None
    rt.steering = ls.ShareSteering(*args, concepts)
    # the neuron map of a slider: value 0.5 x the gain 2, on unit 5
    assert rt.cluster_values({5: 1.0}, "unit") == {"unit_5": 0.5}
    assert rt.cluster_values({5: 1.0}) == {"cluster_0": 0.5}  # the concept registry reads the same neuron as its concept
    unit = rt.steering_for("unit")
    assert unit is rt.steering_for("unit") and unit is not rt.steering and rt.steering_for("concept") is rt.steering
    e = rt.steering.items
    c5 = codes[:, 5]
    want = (c5 @ e) / c5.sum() - e.mean(axis=0)
    np.testing.assert_allclose(unit.centroids[unit.centroid_ids.index("unit_5")], want, atol=1e-12)
    assert len(unit.centroid_ids) == 1024 and len(rt.steering.centroid_ids) == 2  # the concept registry is untouched
    seed = e[[1, 4, 7]].mean(axis=0)
    ranked_u = rt.rank(seed, {5: 1.0}, 0.3, operator="latent-centroid", beta=2.15, registry="unit")
    ranked_c = rt.rank(seed, {5: 1.0}, 0.3, operator="latent-centroid", beta=2.15)
    assert ranked_u["cluster_values"] == {"unit_5": 0.5} and ranked_c["cluster_values"] == {"cluster_0": 0.5}
    shift = unit.step_shift({"unit_5": 0.5}, "latent-centroid", 2.15, rt.steering.user_state(seed))
    np.testing.assert_allclose(shift, 2.15 * 0.5 * want, atol=1e-12)
    assert not np.allclose(ranked_u["scores"], ranked_c["scores"])


# ---- the names in the read-only bars of T and C ---------------------------------------------------------------------


CODE = [
    {"atom_id": "unit_3", "label": "Old concept A", "coef": 0.5, "coef_raw": 0.5},
    {"atom_id": "unit_4", "label": "Old concept A", "coef": -0.25, "coef_raw": -0.25},
    {"atom_id": "unit_3", "label": "Old concept A", "coef": 0.25, "coef_raw": 0.25},
]


def test_the_bars_name_every_unit_by_the_registry_and_merge_by_unit():
    two = {"unit_3": "Same name", "unit_4": "Same name"}  # two units may carry one name: two bars, not one
    named = tb.name_code(CODE, two)
    assert [c["label"] for c in named] == ["Same name"] * 3 and all(c["registry"] == "unit" for c in named)
    assert [c["coef"] for c in named] == [c["coef"] for c in CODE]  # the numbers are untouched
    assert CODE[0]["label"] == "Old concept A" and "registry" not in CODE[0]  # a copy
    bars = tb.top_shown(named, 5, by_atom=True)
    assert [(b["atom_id"], b["label"], b["coef"]) for b in bars] == [("unit_3", "Same name", 0.75), ("unit_4", "Same name", -0.25)]
    old = tb.top_shown(CODE, 5)  # the concept study: merged by the artifact's label, as always
    assert [(b["label"], b["coef"]) for b in old] == [("Old concept A", 0.5)]
    with pytest.raises(ValueError, match="no name"):
        tb.name_code([{"atom_id": "atom_9", "label": "x", "coef": 1.0}], two)


def _runtime():
    rt = lr.LatentRuntime.__new__(lr.LatentRuntime)
    rt.model_id = MODEL
    return rt


def test_the_runtime_names_the_bars_and_the_logged_code_in_a_unit_study_only():
    out = {"code": [dict(c) for c in CODE], "clauses": [{"code": [dict(CODE[0])]}], "rounds": [{"code": [dict(CODE[1])]}]}
    _runtime()._bars(out, {"top_n": 5}, "unit")
    names = {c["cluster_id"]: c["label"] for c in UNITS["clusters"]}
    assert [b["label"] for b in out["shown"]] == [names["unit_3"], names["unit_4"]]
    assert out["clauses"][0]["code"][0]["label"] == names["unit_3"] and out["rounds"][0]["code"][0]["label"] == names["unit_4"]
    assert all(c["registry"] == "unit" for c in out["code"])
    old = {"code": [dict(c) for c in CODE]}
    _runtime()._bars(old, {"top_n": 5}, "concept")
    assert [b["label"] for b in old["shown"]] == ["Old concept A"] and "registry" not in old["code"][0]


def test_t_and_c_hand_the_studys_registry_to_the_runtime(monkeypatch):
    import importlib

    seen = {}

    class Spy:
        def text_bridge(self, query, cfg, beta, clauses=None, **kw):
            seen["text"] = kw
            return {"shown": [], "clauses": [], "code": [], "beta": 1, "k": 1, "nonneg": False, "atom_kind": "decoder",
                    "residual": 0.0, "step_norm": 0.0, "latency_ms": {}}

        def example_step(self, rounds, cfg, beta, **kw):
            seen["example"] = kw
            return {"shown": [], "code": []}

    spy = Spy()
    # the real modules import torch (through sae_recommender); the recommender and the runtime are the stubs here
    sae = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    sae.get_sae_recommender = lambda **kw: None
    monkeypatch.setitem(sys.modules, sae.__name__, sae)
    monkeypatch.setattr(lr, "get_latent_runtime", lambda *a, **kw: spy)
    monkeypatch.delitem(sys.modules, "server.plugins.steering.modalities.text_grounded", raising=False)
    text_grounded = importlib.import_module("server.plugins.steering.modalities.text_grounded")
    monkeypatch.setattr(text_grounded, "get_latent_runtime", lambda *a, **kw: spy)
    try:
        for pool, want in (("units_all", {"registry": "unit"}), ("units_not_mixed", {"registry": "unit"}),
                           ("all", {}), ("not_mixed", {})):
            conf = normalize_study_config(dict(SETTINGS, slider_pool=pool))
            seen.clear()
            text_grounded.apply_text_bridge("more comedy", active_model=conf["models"][1], conf=conf)
            examples.compute_example_step([[{"movie_id": 1, "direction": 1}]], conf=conf, active_model=conf["models"][2])
            assert seen == {"text": want, "example": want}, pool
    finally:
        sys.modules.pop("server.plugins.steering.modalities.text_grounded", None)  # never leave the stubbed copy behind


def test_the_study_artifact_atoms_are_units_so_the_names_can_be_looked_up_at_run_time():
    path = env.DATA / "text_bridge_Qwen3-Embedding-0.6B.npz"
    if not path.is_file():
        pytest.skip("the text-bridge artifact is not present (gitignored)")
    with np.load(path) as d:
        assert str(d["atom_kind"]) == "decoder" and float(d["step_norm"]) == pytest.approx(0.264525)
        assert [str(a) for a in d["atom_ids"]] == ["unit_%d" % n for n in range(1024)] == sorted(BY_ID, key=lambda i: int(i[5:]))
    # nothing of the artifact is rebuilt or read differently: the names come from the registry file


# ---- the dashboard: names repeat, ids do not ----------------------------------------------------------------------


def test_the_concept_tables_keep_two_units_with_one_name_apart():
    twin = [c["cluster_id"] for c in UNITS["clusters"] if c["label"] == "Action & Sci-Fi"][:2]
    assert len(twin) == 2
    assert activity._code_row({"label": "Action & Sci-Fi", "atom_id": twin[0], "registry": "unit"}) != activity._code_row(
        {"label": "Action & Sci-Fi", "atom_id": twin[1], "registry": "unit"})
    assert activity._code_row({"label": "Old concept A", "atom_id": "unit_3"}) == "Old concept A"  # concept study: by label


def test_compute_updated_sliders_signature_keeps_the_concept_call():
    import inspect

    assert inspect.signature(compute_updated_sliders).parameters["registry"].default == "concept"
