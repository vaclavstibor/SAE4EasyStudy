"""The intervention-aware slider catalogue (study option ``slider_pool = "intervention_aware"``; author, 2026-12-13).

One control per SAE feature (456 features, ids "feature_<n>"), named from the effect of its steering step by the naming
experiment of the thesis (slider_pools/intervention_aware_TopKSAE-1024.json, written by the thesis repository's
bench-taste/n4_catalogue_export.py). What these tests pin:

  * the file: 456 features, 567 other named features, one SAE feature per control, nothing merged by name;
  * features that share a name stay separate controls and show different text ("Name · e.g. Movie");
  * a study's catalogue follows from ``slider_pool`` alone; the earlier catalogues (668 and 224 grouped concepts)
    are unchanged and stay the default of a stored study that names no pool;
  * the personalised first screen (16 sliders) and the search list come from the 456 features;
  * a text or example explanation names the dictionary directions that were used with this catalogue's names, also
    for a feature that is not a slider, and never merges two features because their names are equal;
  * the shipped three-approach configuration and the form.

Runs without torch (tests/plugins/steering/slider_pool_env.py stubs the SAE codes; the selection code is real).
"""

import json
import re
import sys
import types
from collections import Counter

import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.plugins.steering.constants import (  # noqa: E402
    CATALOGUE_INTERVENTION_AWARE,
    CATALOGUE_MERGED,
    DEFAULT_SLIDER_POOL,
    SUPPORTED_SLIDER_POOLS,
)
from server.plugins.steering.recommendation import catalogue as cat  # noqa: E402
from server.plugins.steering.recommendation import latent_runtime as lr  # noqa: E402
from server.plugins.steering.recommendation import semantic_registry as reg  # noqa: E402
from server.plugins.steering.recommendation import text_bridge as tb  # noqa: E402
from server.plugins.steering.study_config import (  # noqa: E402
    concept_catalogue_of,
    normalize_slider_pool,
    normalize_study_config,
    slider_pool_of,
)
from server.plugins.steering.study_presets import load_study_presets  # noqa: E402
from tests._minimal_app import make_app  # noqa: E402
from tests.plugins.steering import slider_pool_env as env  # noqa: E402

MODEL = env.MODEL_ID
FILE = env.ROOT / "server/plugins/steering/slider_pools/intervention_aware_TopKSAE-1024.json"
RAW = json.loads(FILE.read_text(encoding="utf-8"))
FORM_SRC = (env.ROOT / "server/plugins/steering/templates/sae_steering_create.html").read_text(encoding="utf-8")
S_MODEL = {"id": "s", "steering_mode": "sliders", "sae": MODEL}
# the earlier registry is a data file (not in git): present on the study machine, absent in a bare checkout
needs_merged_registry = pytest.mark.skipif(not env.REAL_REGISTRY.exists(), reason="the merged registry is not here")


def _registry():
    return reg.load_semantic_clusters(MODEL, CATALOGUE_INTERVENTION_AWARE)


# -- the file -----------------------------------------------------------------------------------------------------


def test_the_file_holds_456_features_one_per_control_and_567_other_names():
    assert (RAW["pool"], RAW["model_id"], RAW["count"]) == ("intervention_aware", MODEL, 456)
    rows = RAW["features"]
    units = [r["unit"] for r in rows]
    assert len(rows) == len(set(units)) == 456
    assert all(r["cluster_id"] == "feature_%d" % r["unit"] and r["label"].strip() for r in rows)
    others = {int(u) for u in RAW["other_names"]}
    assert len(others) == 567 and not others & set(units)  # 1,023 named features in all, each named once
    assert all(0 <= u < 1024 for u in set(units) | others)
    assert RAW["one_feature_per_control"] is True and RAW["source"]  # the files it was made from, with digests


def test_the_registry_is_one_sae_feature_per_control():
    registry = _registry()
    assert registry["catalogue"] == CATALOGUE_INTERVENTION_AWARE
    assert len(registry["clusters"]) == 456
    for c in registry["clusters"]:
        unit = int(c["cluster_id"].split("_")[1])
        assert c["neuron_ids"] == [unit] == registry["cluster_map"][c["cluster_id"]]
        assert registry["neuron_to_cluster"][unit] == c["cluster_id"]
    assert len(registry["neuron_to_cluster"]) == 456
    names = registry["feature_names"]
    assert len(names) == 1023 and sum(n["in_catalogue"] for n in names.values()) == 456


def test_features_that_share_a_name_stay_separate_and_show_different_text():
    """Nothing is merged by name: 30 names are shared by 77 features. Every feature shows its name with one of its most
    promoted movies on its slider (2026-12-14, the supervisor's feedback; before that only beside a shared name; the
    read-only bars keep the earlier text), and no two of the 456 controls show the same text. "rule_text" keeps the text of before for the rule that picks the
    sliders of a screen, so the sliders offered did not change (test_intervention_aware_all_pool.py pins them)."""
    registry = _registry()
    by_name = Counter(c["name"].lower() for c in registry["clusters"])
    shared = [c for c in registry["clusters"] if by_name[c["name"].lower()] > 1]
    assert len({c["name"].lower() for c in shared}) == RAW["labels_shared_by_several_features"]["labels"] == 30
    assert len(shared) == RAW["labels_shared_by_several_features"]["features"] == 77
    assert all(str(r.get("example", "")).strip() for r in RAW["features"])  # the file names a movie for every feature
    for c in registry["clusters"]:
        assert c["label"].startswith(c["name"] + " · e.g. ") and len(c["label"]) <= 84
        assert c["rule_text"] == (c["label"] if by_name[c["name"].lower()] > 1 else c["name"])
        names = registry["feature_names"][c["neuron_ids"][0]]   # a bar keeps the earlier text, the log of a slider step its own
        assert names["label"] == c["rule_text"] and names["slider_label"] == c["label"]
        assert reg.feature_trace(registry["feature_names"], c["neuron_ids"][0])["label"] == c["rule_text"]
        assert reg.feature_trace(registry["feature_names"], c["neuron_ids"][0], on_slider=True)["label"] == c["label"]
    shown = [c["label"].lower() for c in registry["clusters"]]
    assert len(set(shown)) == 456


def test_the_pool_is_every_feature_of_the_catalogue():
    assert reg.load_slider_pool("intervention_aware", MODEL) == frozenset(c["cluster_id"] for c in _registry()["clusters"])
    assert len(reg.load_slider_pool("not_mixed", MODEL)) == 224  # the earlier pool file is untouched


@needs_merged_registry
def test_the_earlier_catalogue_is_untouched():
    merged = reg.load_semantic_clusters(MODEL, CATALOGUE_MERGED)
    assert merged["catalogue"] == CATALOGUE_MERGED and len(merged["clusters"]) == 668
    assert all(c["cluster_id"].startswith("cluster_") for c in merged["clusters"])
    not_mixed = reg.load_slider_pool("not_mixed", MODEL)
    assert len(not_mixed) == 224 and not_mixed <= {c["cluster_id"] for c in merged["clusters"]}


# -- which catalogue a study uses ---------------------------------------------------------------------------------


def test_a_studys_catalogue_follows_from_its_slider_pool_alone():
    assert SUPPORTED_SLIDER_POOLS == {"all", "not_mixed", "intervention_aware", "intervention_aware_all"} and DEFAULT_SLIDER_POOL == "all"
    assert normalize_slider_pool("Intervention_Aware") == "intervention_aware"
    assert concept_catalogue_of({"slider_pool": "intervention_aware"}) == CATALOGUE_INTERVENTION_AWARE
    for stored in ({}, None, {"slider_pool": "all"}, {"slider_pool": "not_mixed"}, {"slider_pool": "nonsense"}):
        assert concept_catalogue_of(stored) == CATALOGUE_MERGED  # a stored study never changes catalogue
    # every feature of the catalogue may be offered: no narrower pool
    assert slider_pool_of({"slider_pool": "intervention_aware"}, S_MODEL) is None
    assert len(slider_pool_of({"slider_pool": "not_mixed"}, S_MODEL)) == 224


def test_an_unknown_catalogue_is_refused_and_outside_a_request_the_merged_one_is_used():
    with pytest.raises(ValueError):
        reg.load_semantic_clusters(MODEL, "something else")
    assert cat.current_catalogue() == CATALOGUE_MERGED and cat.normalize_catalogue(None) == CATALOGUE_MERGED


def test_inside_a_request_the_normalised_study_config_decides_the_catalogue(tmp_path):
    app = make_app(tmp_path)
    with app.test_request_context("/"):
        assert cat.current_catalogue() == CATALOGUE_MERGED
    with app.test_request_context("/"):
        normalize_study_config({"slider_pool": "intervention_aware", "models": [dict(S_MODEL)]})
        assert cat.current_catalogue() == CATALOGUE_INTERVENTION_AWARE
        assert reg.load_semantic_clusters(MODEL)["catalogue"] == CATALOGUE_INTERVENTION_AWARE
        normalize_study_config({"models": [dict(S_MODEL)]})  # a config that names no pool says nothing
        assert cat.current_catalogue() == CATALOGUE_INTERVENTION_AWARE
    with app.test_request_context("/"):
        normalize_study_config({"slider_pool": "not_mixed", "models": [dict(S_MODEL)]})
        assert cat.current_catalogue() == CATALOGUE_MERGED


# -- the first screen and the search list -------------------------------------------------------------------------


def _first_screen(monkeypatch, picks):
    from server.plugins.steering.recommendation import features as F

    env.install(monkeypatch, codes=env.real_codes(), item_ids=env.REAL_ITEMS)
    conf = {"slider_pool": "intervention_aware", "num_sliders": 16}
    return F.personalized_features(
        selected_movies=picks, model_id=MODEL, num_sliders=16,
        pool=slider_pool_of(conf, S_MODEL), catalogue=concept_catalogue_of(conf),
    )


def test_the_personalised_first_screen_is_16_different_features_of_the_catalogue(monkeypatch):
    ids = {c["cluster_id"] for c in _registry()["clusters"]}
    for picks in (env.REAL_PICKS, env.REAL_ITEMS[10:15], env.REAL_ITEMS[200:207]):
        features = _first_screen(monkeypatch, picks)
        assert len(features) == 16
        assert len({str(f["id"]) for f in features}) == 16 and {str(f["id"]) for f in features} <= ids
        labels = [f["label"] for f in features]
        assert len(set(labels)) == 16  # no two sliders on the screen read the same


def test_a_later_screen_keeps_this_catalogue_and_never_offers_a_moved_slider_again(monkeypatch):
    """After Get Recommendations the sliders that were not moved are replaced. The moved one (id feature_<n>) is
    remembered as steered, so no later screen offers it as a new slider, and every new slider is one feature of
    this catalogue."""
    from flask import Flask

    ids = {c["cluster_id"] for c in _registry()["clusters"]}
    first = _first_screen(monkeypatch, env.REAL_ITEMS[:5])
    moved = first[0]["id"]
    app = Flask("later-screen")
    app.config["SECRET_KEY"] = "k"
    later, state = env.later_screen(app, current=first, moved=[moved], last_shown=env.REAL_ITEMS[:20],
                                    catalogue="intervention_aware")
    assert str(moved).startswith("feature_") and state["steered"] == [moved]
    got = [f["id"] for f in later]
    assert len(got) == 16 and len(set(got)) == 16 and set(got) <= ids and moved not in got
    assert not set(got) & {f["id"] for f in first}  # 456 features: a whole new screen, nothing shown before


def test_the_first_screen_differs_between_participants(monkeypatch):
    a = {str(f["id"]) for f in _first_screen(monkeypatch, env.REAL_PICKS)}
    b = {str(f["id"]) for f in _first_screen(monkeypatch, env.REAL_ITEMS[200:207])}
    assert a != b


@needs_merged_registry
def test_the_earlier_catalogue_still_gives_merged_concepts(monkeypatch):
    from server.plugins.steering.recommendation import features as F

    env.install(monkeypatch, codes=env.real_codes(), item_ids=env.REAL_ITEMS)
    conf = {"slider_pool": "not_mixed"}
    features = F.personalized_features(
        selected_movies=env.REAL_PICKS, model_id=MODEL, num_sliders=16,
        pool=slider_pool_of(conf, S_MODEL), catalogue=concept_catalogue_of(conf),
    )
    assert len(features) == 16 and all(str(f["id"]).startswith("cluster_") for f in features)
    assert {str(f["id"]) for f in features} <= reg.load_slider_pool("not_mixed", MODEL)


# -- explanations of a text or example step -----------------------------------------------------------------------


def _runtime(names):
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.catalogue = CATALOGUE_INTERVENTION_AWARE
    runtime.feature_names = names
    return runtime


def test_a_text_step_is_explained_with_this_catalogues_names_also_outside_the_sliders():
    names = {
        3: {"label": "Heist Thrillers", "description": "", "in_catalogue": True},
        4: {"label": "Heist Thrillers · e.g. Heat (1995)", "description": "", "in_catalogue": True},
        9: {"label": "Quiet Dramas", "description": "", "in_catalogue": False},
    }
    code = [
        {"atom_id": "unit_3", "label": "old baseline label", "coef": 0.5, "coef_raw": 1.0},
        {"atom_id": "unit_9", "label": "old baseline label", "coef": -0.4, "coef_raw": -0.8},
        {"atom_id": "unit_77", "label": "old baseline label", "coef": 0.1, "coef_raw": 0.2},
    ]
    out = _runtime(names)._name_atoms({"code": [dict(c) for c in code], "clauses": [{"code": [dict(c) for c in code]}]})
    for part in (out["code"], out["clauses"][0]["code"]):
        assert [(c["atom_id"], c["label"], c["in_catalogue"]) for c in part] == [
            ("unit_3", "Heist Thrillers", True),
            ("unit_9", "Quiet Dramas", False),  # used by the step, not offered as a slider: named and flagged
            ("unit_77", "Feature 77 (no name)", False),  # the one feature without a name is shown as such
        ]
        assert [(c["coef"], c["coef_raw"]) for c in part] == [(c["coef"], c["coef_raw"]) for c in code]  # step untouched


def test_the_earlier_catalogue_keeps_the_artifacts_labels():
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    code = [{"atom_id": "unit_3", "label": "Baseline", "coef": 0.5}]
    assert runtime.catalogue == CATALOGUE_MERGED and runtime.feature_names is None
    assert runtime._name_atoms({"code": [dict(c) for c in code]})["code"] == code


def test_the_shown_bars_never_merge_two_features_because_their_names_are_equal():
    same = [{"atom_id": "unit_1", "label": "A", "coef": 0.4, "merge_key": "unit_1"},
            {"atom_id": "unit_2", "label": "A", "coef": 0.3, "merge_key": "unit_2"},
            {"atom_id": "unit_1", "label": "A", "coef": 0.2, "merge_key": "unit_1"}]  # the same feature in two clauses
    shown = tb.top_shown(same, 5)
    assert [(c["atom_id"], round(c["coef"], 6), c["atoms"]) for c in shown] == [
        ("unit_1", 0.6, ["unit_1"]), ("unit_2", 0.3, ["unit_2"])]
    # the earlier catalogue: atoms of one grouped concept share its label and are one bar, as before
    legacy = [{k: v for k, v in c.items() if k != "merge_key"} for c in same]
    assert [(c["label"], round(c["coef"], 6), c["atoms"]) for c in tb.top_shown(legacy, 5)] == [
        ("A", 0.9, ["unit_1", "unit_2"])]


def test_the_older_text_methods_are_refused_with_this_catalogue():
    runtime = _runtime({})
    with pytest.raises(ValueError, match="text bridge"):
        runtime.grounder_for("t1")
    with pytest.raises(ValueError, match="text bridge"):
        runtime.text_centroid("space", {})


def test_the_runtime_is_kept_per_catalogue(monkeypatch):
    built = []

    class Recommender:
        def load(self):
            return None

    def fake_init(self, recommender, model_id, dataset_variant=None, catalogue=CATALOGUE_MERGED):
        built.append((model_id, catalogue))
        self.catalogue = catalogue

    monkeypatch.setattr(lr, "_RUNTIMES", {})
    monkeypatch.setattr(lr.LatentRuntime, "__init__", fake_init)
    rec = Recommender()
    merged = lr.get_latent_runtime(rec, MODEL)  # outside a request: the merged concepts
    new = lr.get_latent_runtime(rec, MODEL, CATALOGUE_INTERVENTION_AWARE)
    assert merged is lr.get_latent_runtime(rec, MODEL, CATALOGUE_MERGED) and new is not merged
    assert new is lr.get_latent_runtime(rec, MODEL, CATALOGUE_INTERVENTION_AWARE)
    assert built == [(MODEL, CATALOGUE_MERGED), (MODEL, CATALOGUE_INTERVENTION_AWARE)]


# -- the shipped study and the form -------------------------------------------------------------------------------


def test_the_three_approach_preset_uses_the_feature_step_and_this_catalogue():
    preset = next(p for p in load_study_presets() if p["id"] == "three-way-study")
    conf = preset["config"]
    assert preset["source"] == "qa/configs/study_s_t_c_feature.json"
    assert conf["slider_pool"] == "intervention_aware" and conf["num_sliders"] == 16
    assert (conf["reranking_strategy"], conf["slider_step_norm"], conf["step_per_action"]) == (
        "latent-feature", 0.1322625, True)  # the approved step and the shared step length: unchanged
    models = {m["id"]: m for m in conf["models"]}
    assert models["t"]["text_evidence"] == "text-bridge"  # the only text method defined for this catalogue
    assert models["t"]["text_bridge"]["step_norm"] == models["c"]["example_step"]["step_norm"] == 0.1322625
    normalised = normalize_study_config(conf)
    assert normalised["slider_pool"] == "intervention_aware"


def test_the_form_offers_the_features_first_and_the_earlier_catalogues_only_as_legacy():
    """A new study gets the 456 intervention-aware features; the one visible choice is the switch that adds the
    experimental features (test_intervention_aware_all_pool.py). The earlier catalogues (224 and 668 grouped concepts)
    are no equal choices any more: they sit in the collapsed Legacy configurations (author, 2026-12-13)."""
    card = FORM_SRC[FORM_SRC.index('id="catalogue-card"'):FORM_SRC.index('<div class="groups">')]
    assert "<h2>SAE feature catalogue</h2>" in card and 'id="include-experimental"' in card
    # the catalogue block names no earlier catalogue: only a button back to the current one (shown when one is chosen)
    assert re.findall(r'data-pool="([a-z_]+)"', card) == ["intervention_aware"]
    assert "not_mixed" not in card and "grouped" not in card
    legacy = FORM_SRC[FORM_SRC.index('<details class="legacy-settings'):]
    legacy = legacy[:legacy.index("</details>")]
    control = legacy[legacy.index('id="legacy-catalogue"'):]
    control = control[:control.index("</div>")]
    assert re.findall(r'data-pool="([a-z_]+)"', control) == ["intervention_aware", "not_mixed", "all"]
    # outside the legacy block no control names an earlier catalogue
    outside = FORM_SRC[:FORM_SRC.index('<details class="legacy-settings')]
    assert 'data-pool="not_mixed"' not in outside and 'data-pool="all"' not in outside
    assert '<select id="slider-pool"' not in FORM_SRC and 'data-input="slider-pool"' not in FORM_SRC
    assert "Slider catalogue" not in FORM_SRC and "Sliders offered" not in FORM_SRC
