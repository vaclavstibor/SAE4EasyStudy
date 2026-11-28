"""The study's slider pool (study option ``slider_pool``; the author's decision of 2026-11-28).

With "not_mixed" an approach with concept sliders offers only the 224 clear sliders
(slider_pools/not_mixed_TopKSAE-1024.json): the first screen, the later screens (the profile list, the global fill,
the fall-back to shown sliders) and the concept search (the page's catalogue, /search-features); a slider outside
the pool cannot be moved through /adjust-features. Every other rule applies unchanged to the pool's concepts.
With "all" (the default) the selection is byte-identical to the code before the option: the goldens below were taken
with that code on the same inputs. The text and click conditions are untouched.

Runs without torch (tests/plugins/steering/slider_pool_env.py stubs the SAE codes; the selection code is real).
"""

import json
import sys
import types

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
from server.plugins.steering.persistence.models import SaeStudyRun  # noqa: E402
from server.plugins.steering.plugin import bp as steering_bp  # noqa: E402
from server.plugins.steering.recommendation import features as F  # noqa: E402
from server.plugins.steering.recommendation import semantic_registry  # noqa: E402
from server.plugins.steering.service import iteration_controller as ic  # noqa: E402
from server.plugins.steering.study_config import (  # noqa: E402
    normalize_study_config,
    slider_pool_of,
)
from tests._minimal_app import make_app  # noqa: E402
from tests.plugins.steering import slider_pool_env as env  # noqa: E402
from tests.plugins.steering.flow_env import (  # noqa: E402
    Loader,
    client_for,
    close,
    make_flow,
    post,
    show_first_list,
)
from tests.plugins.steering.test_interface_js_logic import SRC, _function_source  # noqa: E402

POOL_FILE = env.ROOT / "server/plugins/steering/slider_pools/not_mixed_TopKSAE-1024.json"
THESIS_SOURCE = env.ROOT.parent / "bench-taste/out/k_slider_pool.json"
CONFIGS = env.ROOT / "qa/configs"

# Today's selection (the code before the option) on the inputs of slider_pool_env: sha256 of the JSON the page gets.
SELECTION = {
    "syn_first": "d1e0a1de0c599e6988cdb30dcbadb85df7fded57c487abe6cc0d37177caab377",
    "syn_first_global_algorithm": "5a1a99870515cee4b12246a0da78a03daa278c9c087c3f30fa19bda1cee083b1",
    "syn_first_no_picks": "5a1a99870515cee4b12246a0da78a03daa278c9c087c3f30fa19bda1cee083b1",
    "syn_global_128": "7d741e32c3e6d013f77a2ae2a8d923b39eff3d2b18fec8d2dc70d13a550c2b5a",
    "syn_profile_64": "afcc50873db6de7f05394c7bf5c3cb2d6f0c5833f821f4be27217e416164ae0c",
    "syn_later": "ed659e72ce06671fbe8a24059cd5475fc668d10fff2c60d89d0803af4d0beaa9",
    "syn_later_state": "67bfed15ed6a03ebfc34dbd3d72ef0a3b30c54560a051d2657d6f65124a62ec4",
    "real_first": "dc1cb1901ff47b3b10b2183ccfa0c98882f0d095c687e1d0c7847bbc5d63167a",
    "real_first_global_algorithm": "a953845f468846f79f663f33c55bfe5b0174711c3ae7b1f2dcd8194ceadc400a",
    "real_first_no_picks": "a953845f468846f79f663f33c55bfe5b0174711c3ae7b1f2dcd8194ceadc400a",
    "real_global_128": "d4af2e41d9c319196e6c8e55841d7d6c9a482a1d8d490dac0130219454275bf7",
    "real_profile_64": "9b3466018016789e0f3f84787497e1176ff1ce5c91623d4234188b176984b758",
    "real_later": "680601b0319edd37d1828728f846f0a0bd6d8b4625982982ff420accff4b49c2",
    "real_later_state": "e8fc11b0036a250f4f1784fad91cb5e845e0cadf5424ddadddceb67130df837d",
}
# The page (features, the catalogue the client-side search reads) and /search-features, the same way.
PAGE = {
    "syn_features": "d1e0a1de0c599e6988cdb30dcbadb85df7fded57c487abe6cc0d37177caab377",
    "syn_catalog": "31ece33f4f037ac61a5eef132da5c98059b10e4cdc91b5f6720052a49c9d6817",
    "syn_search_dra": "8509363209af4e9a0294a316c80627a6c6e4d18f6eadc29f9eb361fe6942fb1e",
    "syn_search_horror": "9cc52de9d2bba8889fdc7359477f55ade2fea5d1897f2a89f3ddbb253dd61d6f",
    "syn_search_space": "6e5119c1116664b2b6a939c9922ed8fb0d4a9b8690eeae9e8968cfbf8ac29e59",
    "syn_search_ac": "b1f7c254780b462e14622c7e117edcdce1c8ccb532643450c286b838fac91b38",
    "real_features": "dc1cb1901ff47b3b10b2183ccfa0c98882f0d095c687e1d0c7847bbc5d63167a",
    "real_catalog": "36883122dcbe3686e7f3888c460f39b51512c07a50e1d352219c1722898ddfe5",
    "real_search_dra": "b37dab14f8420fb4203bb65d54aa76f9bce54c429863dc12f6b35c4d5433be52",
    "real_search_horror": "c9a30e80b88c8c4ade42d0ec3fc7b06bd59bd01a7d1fa22110befaf686b63c95",
    "real_search_space": "fd41efc7078321a1c78e70467652b59c262f152ec6009c762fc9b4c1a751f09b",
    "real_search_ac": "aa45a13373793905d7f3db8d310fd6e232371594bdb9f7e5e231edd321ba41b1",
}
QUERIES = ("dra", "horror", "space", "ac")
# the inputs the real goldens were taken on
REAL_INPUTS = {
    "registry": "f41c1083c353daa621de7a0ef5e09637ea8b66955262c85f2406961263900a6e",
    "labels": "9306bf93bdbd0d3836d1ad5ef559427b07e4c95f3dcc39ba5c6adc16845fdc4d",
}
HAS_REAL = env.REAL_REGISTRY.is_file() and env.REAL_LABELS.is_file()
REAL_IS_GOLDEN = HAS_REAL and (env.sha256_file(env.REAL_REGISTRY), env.sha256_file(env.REAL_LABELS)) == (
    REAL_INPUTS["registry"], REAL_INPUTS["labels"])
needs_real = pytest.mark.skipif(not HAS_REAL, reason="the registry data files are not present (gitignored)")
KINDS = ["syn", pytest.param("real", marks=needs_real)]

# the three conditions as the study configures them (sequential, fixed order), the pool switched by the test
SETTINGS = {
    "models": [
        {"id": "s", "name": "S", "sae": "TopKSAE-1024", "steering_mode": "sliders", "enabled_modalities": ["sliders", "reset"]},
        {"id": "t", "name": "T", "sae": "TopKSAE-1024", "steering_mode": "text", "enabled_modalities": ["text", "reset"],
         "text_evidence": "text-bridge"},
        {"id": "c", "name": "C", "sae": "TopKSAE-1024", "steering_mode": "examples", "enabled_modalities": ["examples", "reset"]},
    ],
    "comparison_mode": "sequential", "randomize_approach_order": False, "reranking_strategy": "latent-centroid",
    "num_iterations": 3, "num_recommendations": 20,
}
SLIDERS = {"sae": env.MODEL_ID, "steering_mode": "sliders", "feature_selection_algorithm": "personalized_grouped_topk"}


def _ids(features):
    return [str(f["id"]) for f in features]


def _restricted(registry, pool):
    """The registry with only the pool's concepts: what 'the same rule over the pool's candidates' sees."""
    clusters = [c for c in registry["clusters"] if c["cluster_id"] in pool]
    return {"clusters": clusters, "cluster_map": {c["cluster_id"]: c["neuron_ids"] for c in clusters},
            "neuron_to_cluster": {n: c["cluster_id"] for c in clusters for n in c["neuron_ids"]}}


def _inputs(kind, monkeypatch, registry=None):
    """Stub the inputs; returns (registry, picks, last shown list, the pool to use with the option on)."""
    if kind == "syn":
        reg = registry or env.synthetic_registry()
        env.install(monkeypatch, codes=env.synthetic_codes(), item_ids=env.SYN_ITEMS, registry=reg,
                    labels=env.synthetic_labels())
        monkeypatch.setattr(semantic_registry, "load_slider_pool", lambda pool, model_id=None: env.SYN_POOL)
        return reg, env.SYN_PICKS, env.SYN_LAST_SHOWN, env.SYN_POOL
    env.install(monkeypatch, codes=env.real_codes(), item_ids=env.REAL_ITEMS, registry=registry)
    reg = registry or semantic_registry.load_semantic_clusters(env.MODEL_ID)
    return reg, env.REAL_PICKS, env.REAL_LAST_SHOWN, semantic_registry.load_slider_pool("not_mixed", env.MODEL_ID)


@pytest.fixture()
def flask_app():
    from flask import Flask

    app = Flask("slider-pool")
    app.config["SECRET_KEY"] = "k"
    return app


# ---- the pool file --------------------------------------------------------------------------------------------


def test_the_pool_file_has_224_distinct_ids_and_its_header():
    doc = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    assert (doc["pool"], doc["model_id"], doc["count"], doc["date"]) == ("not_mixed", "TopKSAE-1024", 224, "2026-11-28")
    assert "no unit marked mixed" in doc["rule"] and doc["source"].startswith("bench-taste/out/k_slider_pool.json")
    assert len(doc["source_sha256"]) == 64 and doc["made_by"] == "bench-taste/k_slider_pool_export.py"
    ids = doc["cluster_ids"]
    assert len(ids) == len(set(ids)) == 224 and all(i.startswith("cluster_") for i in ids)
    assert semantic_registry.load_slider_pool("not_mixed", "TopKSAE-1024") == frozenset(ids)


@needs_real
def test_every_pool_id_is_a_concept_of_the_shipped_registry():
    doc = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    registry = {c["cluster_id"] for c in semantic_registry.load_semantic_clusters(env.MODEL_ID)["clusters"]}
    assert len(registry) == 668 and set(doc["cluster_ids"]) <= registry
    assert doc["registry_sha256"] == env.sha256_file(env.REAL_REGISTRY)


@pytest.mark.skipif(not THESIS_SOURCE.is_file(), reason="the thesis repository's job-K output is not next to the app")
def test_the_pool_file_is_the_not_mixed_list_of_the_thesis_source():
    doc = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    assert env.sha256_file(THESIS_SOURCE) == doc["source_sha256"]
    rows = json.loads(THESIS_SOURCE.read_text(encoding="utf-8"))["sliders"]
    assert doc["cluster_ids"] == [r["cluster_id"] for r in rows if r["kind"] == "not mixed"]


def test_a_missing_or_inconsistent_pool_file_fails_loudly(tmp_path, monkeypatch):
    path = tmp_path / "pool.json"
    monkeypatch.setattr(semantic_registry, "slider_pool_path", lambda pool, model_id=None: str(path))
    monkeypatch.setattr(semantic_registry, "SLIDER_POOL_CACHE", {})
    with pytest.raises(RuntimeError, match="not found"):
        semantic_registry.load_slider_pool("not_mixed", "TopKSAE-1024")
    good = {"pool": "not_mixed", "model_id": "TopKSAE-1024", "count": 2, "cluster_ids": ["cluster_2", "cluster_3"]}
    for bad in ({"count": 3}, {"cluster_ids": ["cluster_2", "cluster_2"]}, {"pool": "all"}, {"model_id": "other"},
                {"cluster_ids": [], "count": 0}):
        path.write_text(json.dumps(dict(good, **bad)), encoding="utf-8")
        with pytest.raises(RuntimeError, match="does not match"):
            semantic_registry.load_slider_pool("not_mixed", "TopKSAE-1024")
    path.write_text(json.dumps(good), encoding="utf-8")
    assert semantic_registry.load_slider_pool("not_mixed", "TopKSAE-1024") == {"cluster_2", "cluster_3"}


# ---- the option ---------------------------------------------------------------------------------------------


def test_the_option_is_off_by_default_and_normalised_like_the_other_options():
    assert normalize_study_config({})["slider_pool"] == "all"
    assert normalize_study_config({"slider_pool": " Not_Mixed "})["slider_pool"] == "not_mixed"
    assert normalize_study_config({"slider_pool": "clear"})["slider_pool"] == "all"  # unknown -> the default


def test_only_approaches_that_offer_concepts_by_hand_get_the_pool():
    pool = semantic_registry.load_slider_pool("not_mixed", "TopKSAE-1024")
    conf = normalize_study_config(dict(SETTINGS, slider_pool="not_mixed"))
    assert [slider_pool_of(conf, m) for m in conf["models"]] == [pool, None, None]  # S yes; T and C no
    for mode in ("sliders", "toggles", "both"):
        assert slider_pool_of(conf, {"steering_mode": mode, "sae": "TopKSAE-1024"}) == pool
    for mode in ("text", "examples", "none"):
        assert slider_pool_of(conf, {"steering_mode": mode, "sae": "TopKSAE-1024"}) is None
    off = normalize_study_config(SETTINGS)
    assert all(slider_pool_of(off, m) is None for m in off["models"])


def test_the_december_study_config_sets_the_pool_and_the_other_configs_keep_the_default():
    raw = json.loads((CONFIGS / "study_s_t_c.json").read_text(encoding="utf-8"))
    conf = normalize_study_config(raw)
    assert raw["slider_pool"] == conf["slider_pool"] == "not_mixed"
    assert [slider_pool_of(conf, m) is not None for m in conf["models"]] == [True, False, False]
    for name in ("study_s_vs_t.json", "demo_hybrid.json", "study_s_t0_t2.json"):
        other = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
        assert "slider_pool" not in other and normalize_study_config(other)["slider_pool"] == "all", name


# ---- off: byte-identical to the code before the option ------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_with_the_option_off_the_selection_is_byte_identical_to_before(kind, monkeypatch, flask_app):
    if kind == "real" and not REAL_IS_GOLDEN:
        pytest.skip("the registry or the unit statistics differ from the files the goldens were taken on")
    _, picks, last, _ = _inputs(kind, monkeypatch)
    conf = normalize_study_config({})  # slider_pool = "all"
    first = F.select_slider_features(selected_movies=picks, conf=conf, active_model_cfg=SLIDERS, num_sliders=16)[:16]
    got = {
        "first": first,
        "first_global_algorithm": F.select_slider_features(
            selected_movies=picks, conf=conf, num_sliders=16,
            active_model_cfg=dict(SLIDERS, feature_selection_algorithm="global_label_topk"))[:16],
        "first_no_picks": F.select_slider_features(selected_movies=[], conf=conf, active_model_cfg=SLIDERS,
                                                   num_sliders=16)[:16],
        "global_128": F.get_sae_features(top_k=128, model_id=env.MODEL_ID),
        "profile_64": F.personalized_features(selected_movies=last, model_id=env.MODEL_ID, num_sliders=64),
    }
    later, state = env.later_screen(flask_app, current=first, moved=[first[0]["id"]], last_shown=last)
    got["later"] = later
    for name, features in got.items():
        assert env.digest(features) == SELECTION["%s_%s" % (kind, name)], name
    assert env.digest(state) == SELECTION["%s_later_state" % kind]


# ---- on: only pool sliders, the rules unchanged --------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_the_first_screen_offers_only_pool_sliders_by_the_same_rule(kind, monkeypatch):
    registry, picks, _, pool = _inputs(kind, monkeypatch)
    conf = normalize_study_config({"slider_pool": "not_mixed"})
    screens = {}
    for name, model, movies in (("personal", SLIDERS, picks), ("no_picks", SLIDERS, []),
                                ("global", dict(SLIDERS, feature_selection_algorithm="global_label_topk"), picks)):
        screens[name] = F.select_slider_features(selected_movies=movies, conf=conf, active_model_cfg=model,
                                                 num_sliders=16)[:16]
        assert screens[name] and set(_ids(screens[name])) <= pool, name
    # the word rule and every other rule over the pool's candidates: the same as the old code on a registry that
    # holds only the pool's concepts
    _inputs(kind, monkeypatch, registry=_restricted(registry, pool))
    off = normalize_study_config({})
    assert env.canonical(screens["personal"]) == env.canonical(
        F.select_slider_features(selected_movies=picks, conf=off, active_model_cfg=SLIDERS, num_sliders=16)[:16])
    assert env.canonical(screens["no_picks"]) == env.canonical(F.get_sae_features(top_k=16, model_id=env.MODEL_ID))
    if kind == "syn":
        # 14 pool concepts, some silent for these picks, the word rule drops none of the rest: fewer than 16 are
        # shown, and nothing fills the gap (the first screen has no fill)
        codes = env.synthetic_codes()[[env.SYN_ITEMS.index(m) for m in picks]].mean(axis=0)
        positive = [c["cluster_id"] for c in registry["clusters"]
                    if c["cluster_id"] in pool and codes[c["neuron_ids"]].mean() > 0]
        assert set(_ids(screens["personal"])) == set(positive) and len(positive) < 16
        assert not {"cluster_30", "cluster_31"} & set(_ids(screens["personal"]))
    else:
        assert len(screens["personal"]) == 16


@pytest.mark.parametrize("kind", KINDS)
def test_later_screens_offer_only_pool_sliders_and_fill_from_the_pool(kind, monkeypatch, flask_app):
    registry, picks, last, pool = _inputs(kind, monkeypatch)
    conf = normalize_study_config({"slider_pool": "not_mixed"})
    first = F.select_slider_features(selected_movies=picks, conf=conf, active_model_cfg=SLIDERS, num_sliders=16)[:16]
    moved = [first[0]["id"]]
    # a long list on screen, and a list of one movie (the profile offers few new sliders: the global fill must act)
    cases = {"list": last, "one_movie": last[:1]}
    outs = {}
    for name, shown in cases.items():
        out, state = env.later_screen(flask_app, current=first, moved=moved, last_shown=shown, pool=pool)
        assert out and set(_ids(out)) <= pool and moved[0] not in _ids(out), name
        assert set(state["shown"]) <= pool and state["steered"] == moved, name
        outs[name] = (out, state)
    profile = F.personalized_features(selected_movies=last[:1], model_id=env.MODEL_ID, num_sliders=64, pool=pool)
    from_global = set(_ids(outs["one_movie"][0])) - set(_ids(profile))
    assert from_global and from_global <= pool  # filled from the global list, which is the pool's too
    global_list = F.get_sae_features(top_k=128, model_id=env.MODEL_ID, pool=pool)
    assert set(_ids(global_list)) <= pool and from_global <= set(_ids(global_list))
    if kind == "syn":  # the two concepts that never fire can only come from the global fill
        assert {"cluster_30", "cluster_31"} & set(_ids(outs["list"][0]))
    # the same rule over the pool's candidates (profile list, near-duplicate filter, moved never again, global fill)
    _inputs(kind, monkeypatch, registry=_restricted(registry, pool))
    for name, shown in cases.items():
        out, state = env.later_screen(flask_app, current=first, moved=moved, last_shown=shown)
        assert (env.canonical(out), state) == (env.canonical(outs[name][0]), outs[name][1]), name
    assert env.canonical(F.get_sae_features(top_k=128, model_id=env.MODEL_ID)) == env.canonical(global_list)


# ---- the page and the concept search -----------------------------------------------------------------------------


def _page_and_search(kind, monkeypatch, tmp_path, settings):
    """{phase: (features, catalogue, {query: /search-features rows})} for the three blocks S, T, C."""
    from flask import session

    from server.plugins.steering.service import session_controller as sc
    from server.plugins.utils import data_loading

    _, picks, _, _ = _inputs(kind, monkeypatch)
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(data_loading, "load_ml_dataset", lambda *a, **kw: Loader())
    monkeypatch.setattr(sc, "generate_steered_recommendations_for_model", lambda **kw: {"recommendations": [], "debug": {}})
    app = make_app(tmp_path, settings=settings)
    app.register_blueprint(steering_bp)
    out = {}
    try:
        for phase in (0, 1, 2):
            with app.test_request_context("/"):
                session.update({"user_study_id": 1, "current_phase": phase, "approach_order": [0, 1, 2],
                                "elicitation_selected_movies": list(picks), "iteration": 1})
                ctx = sc.build_steering_page_context(lambda conf: (1280, 720, ""), lambda conf, i: False)
            client = app.test_client()
            with client.session_transaction() as s:
                s.update({"user_study_id": 1, "current_phase": phase, "approach_order": [0, 1, 2]})
            found = {q: client.get("/sae_steering/search-features?q=%s" % q).get_json() for q in QUERIES}
            out[phase] = (ctx["features"], ctx["all_clusters_catalog"], found)
    finally:
        with app.app_context():
            db.session.remove()
    return out


@pytest.mark.parametrize("kind", KINDS)
def test_s_offers_and_finds_only_pool_sliders_and_t_and_c_are_unchanged(kind, monkeypatch, tmp_path):
    if kind == "real" and not REAL_IS_GOLDEN:
        pytest.skip("the registry or the unit statistics differ from the files the goldens were taken on")
    registry, _, _, pool = _inputs(kind, monkeypatch)
    on = _page_and_search(kind, monkeypatch, tmp_path / "on", dict(SETTINGS, slider_pool="not_mixed"))
    features, catalog, found = on[0]
    assert features and set(_ids(features)) <= pool
    assert _ids(catalog) == [c["cluster_id"] for c in registry["clusters"] if c["cluster_id"] in pool]
    assert len(catalog) == (14 if kind == "syn" else 224)
    for q, rows in found.items():
        assert set(_ids(rows)) <= pool, q
    assert any(found.values())  # the search still finds pool concepts
    for phase in (1, 2):  # T and C with the option on: exactly what every block gets with the option off
        features, catalog, found = on[phase]
        assert env.digest(features) == PAGE[kind + "_features"] and env.digest(catalog) == PAGE[kind + "_catalog"]
        for q, rows in found.items():
            assert env.digest(rows) == PAGE["%s_search_%s" % (kind, q)], (phase, q)
    off = _page_and_search(kind, monkeypatch, tmp_path / "off", SETTINGS)
    for phase in (0, 1, 2):  # the option off: byte-identical to the code before it
        features, catalog, found = off[phase]
        assert env.digest(features) == PAGE[kind + "_features"] and env.digest(catalog) == PAGE[kind + "_catalog"]
        for q, rows in found.items():
            assert env.digest(rows) == PAGE["%s_search_%s" % (kind, q)], (phase, q)


def test_the_page_search_reads_only_the_catalogue_the_server_filtered():
    assert "const ALL_CLUSTERS = {{ all_clusters_catalog | tojson }};" in SRC
    assert "for (const c of ALL_CLUSTERS)" in _function_source("clientSideSearch")
    assert SRC.count("ALL_CLUSTERS") == 2  # defined once, read once (by the search); nothing else lists concepts
    assert "search-features" not in SRC  # the page never asks the server for other concepts


# ---- the slider endpoint: a slider outside the pool cannot be moved ---------------------------------------------------


def _two_blocks(pool=None):
    settings = {"models": [dict(SETTINGS["models"][0]), dict(SETTINGS["models"][1])], "comparison_mode": "sequential",
                "enable_comparison": True, "randomize_approach_order": False, "reranking_strategy": "latent-centroid",
                "num_iterations": 3, "num_recommendations": 20}
    if pool:
        settings["slider_pool"] = pool
    return settings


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


def _adjust(client, adjustments):
    body = {"adjustments": adjustments, "interaction_mode": "cumulative", "liked_movies": [],
            "preferences_approved": True, "excluded_movies": [], "suppressed_features": []}
    return post(client, "/sae_steering/adjust-features", body).get_json()


def test_a_slider_outside_the_pool_cannot_be_moved(flow, monkeypatch):
    pool = semantic_registry.load_slider_pool("not_mixed", "TopKSAE-1024")
    assert "cluster_2" in pool and not {"cluster_0", "cluster_1"} & pool  # flow_env's catalogue: cluster_0 .. 15
    app, pid, calls = flow(_two_blocks("not_mixed"))
    refreshes = []
    monkeypatch.setattr(ic, "compute_updated_sliders", lambda current_features=None, **kw: refreshes.append(kw) or current_features)
    client = client_for(app, pid)
    show_first_list(client, calls)
    with client.session_transaction() as s:
        before = {k: s.get(k) for k in ("cumulative_adjustments", "user_touched_features", "iteration",
                                        "seen_movies_per_phase", "steering_state_at_last_list")}
    for adjustments in ({"cluster_0": 0.5}, {"cluster_2": 0.5, "cluster_1": -0.5}, {"5": 0.5}):
        data = _adjust(client, adjustments)
        assert data["status"] == "error" and data["recommendations"] == [], adjustments
        outside = sorted(k for k in adjustments if k not in pool)
        assert ", ".join(outside) in data["message"]
        with client.session_transaction() as s:  # nothing changed: no value stored, no round counted
            assert {k: s.get(k) for k in before} == before
    assert calls == [] and refreshes == []
    assert StudyEvent.query.filter_by(type="feature-adjustment").count() == 0
    data = _adjust(client, {"cluster_2": 0.5, "cluster_0": 0.0})  # a pool slider moves; an untouched one is no move
    assert data["status"] == "success"
    with client.session_transaction() as s:
        assert s["cumulative_adjustments"] == {"2": 1.0}  # the unit of cluster_2 in flow_env's map, x 2 (gain)
    assert len(refreshes) == 1 and refreshes[0]["pool"] == pool  # the later screens draw from the pool


def test_with_the_option_off_any_registry_slider_can_be_moved(flow, monkeypatch):
    app, pid, calls = flow(_two_blocks())
    refreshes = []
    monkeypatch.setattr(ic, "compute_updated_sliders", lambda current_features=None, **kw: refreshes.append(kw) or current_features)
    client = client_for(app, pid)
    show_first_list(client, calls)
    assert _adjust(client, {"cluster_0": 0.5})["status"] == "success"
    assert refreshes[0]["pool"] is None


def test_the_text_block_is_not_checked_against_the_pool(flow):
    """T's values come from its text and may name any concept (the bars explain a step, they offer no control)."""
    app, pid, calls = flow(_two_blocks("not_mixed"))
    client = client_for(app, pid, phase=1)
    show_first_list(client, calls)
    assert _adjust(client, {"cluster_0": 0.5})["status"] == "success"


# ---- logged with every session ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("pool", ["not_mixed", None])
def test_the_option_is_recorded_with_every_session_and_exported(flow, pool):
    app, pid, calls = flow(_two_blocks(pool))
    client = client_for(app, pid)
    show_first_list(client, calls)
    assert _adjust(client, {"cluster_2": 0.5})["status"] == "success"
    want = pool or "all"
    assert SaeStudyRun.query.filter_by(participation_id=pid).one().config_snapshot["slider_pool"] == want
    files = export_mod.build_export("g1")
    import csv
    import io

    rows = list(csv.DictReader(io.StringIO(files["sae_study_run.csv"].decode("utf-8"))))
    assert [json.loads(r["config_snapshot"])["slider_pool"] for r in rows] == [want]
