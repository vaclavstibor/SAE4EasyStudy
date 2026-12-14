"""The experimental slider pool ``intervention_aware_all`` (custom configurations only; the study uses ``intervention_aware``).

Every named SAE feature is one slider: the 456 features of the study catalogue plus the 567 others of the same file
(1,023), never merged by name. The 567 carry ``evidence`` "limited" (their ``in_catalogue`` stays False) and are shown
with a mark; names shared by several features show the example movie, else the feature number, so no two controls read
the same. What stays as it was: the study catalogue, its first screen and its search list (digests taken with the code
before this pool existed), the default pool, the presets and the study configuration files.
Runs without torch (tests/plugins/steering/slider_pool_env.py stubs the SAE codes; the selection code is real).
"""

import json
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
    CATALOGUE_INTERVENTION_AWARE_ALL,
    DEFAULT_SLIDER_POOL,
)
from server.plugins.steering.recommendation import features as F  # noqa: E402
from server.plugins.steering.recommendation import semantic_registry as reg  # noqa: E402
from server.plugins.steering.study_config import (  # noqa: E402
    concept_catalogue_of,
    normalize_slider_pool,
    normalize_study_config,
    slider_pool_of,
)
from server.plugins.steering.study_presets import load_study_presets, study_setup_lines  # noqa: E402
from tests.plugins.steering import slider_pool_env as env  # noqa: E402
from tests.plugins.steering.test_intervention_aware_catalogue import FILE, FORM_SRC, RAW, S_MODEL  # noqa: E402
from tests.plugins.steering.test_slider_pool import SETTINGS, _page_and_search  # noqa: E402

MODEL = env.MODEL_ID
CONF = {"slider_pool": "intervention_aware_all", "num_sliders": 16}


def _all():
    return reg.load_semantic_clusters(MODEL, CATALOGUE_INTERVENTION_AWARE_ALL)


# -- the registry ---------------------------------------------------------------------------------------------------


def test_the_pool_is_every_named_feature_one_slider_each():
    registry = _all()
    assert registry["catalogue"] == CATALOGUE_INTERVENTION_AWARE_ALL and len(registry["clusters"]) == 1023
    for c in registry["clusters"]:
        unit = int(c["cluster_id"].split("_")[1])
        assert c["cluster_id"] == "feature_%d" % unit and c["neuron_ids"] == [unit] == registry["cluster_map"][c["cluster_id"]]
    assert len(registry["neuron_to_cluster"]) == len(registry["feature_names"]) == 1023
    assert reg.load_slider_pool("intervention_aware_all", MODEL) == frozenset(c["cluster_id"] for c in registry["clusters"])
    study = reg.load_semantic_clusters(MODEL, CATALOGUE_INTERVENTION_AWARE)
    assert {c["cluster_id"] for c in study["clusters"]} < {c["cluster_id"] for c in registry["clusters"]}
    assert len(study["clusters"]) == 456  # the study catalogue is still the 456


def test_the_567_others_carry_limited_evidence_and_the_456_do_not():
    registry = _all()
    others = {int(u) for u in RAW["other_names"]}
    study_units = {r["unit"] for r in RAW["features"]}
    for c in registry["clusters"]:
        unit = c["neuron_ids"][0]
        limited = unit in others
        assert c["evidence"] == ("limited" if limited else "selected") and reg.has_limited_evidence(c) is limited
        info = registry["feature_names"][unit]
        assert info["evidence"] == c["evidence"] and info["in_catalogue"] is (not limited)  # in_catalogue as before
    assert sum(reg.has_limited_evidence(c) for c in registry["clusters"]) == 567
    assert sum(not reg.has_limited_evidence(c) for c in registry["clusters"]) == 456 and study_units.isdisjoint(others)
    # the study catalogue says the same about its own names; nothing in it is marked
    study = reg.load_semantic_clusters(MODEL, CATALOGUE_INTERVENTION_AWARE)
    assert {c["evidence"] for c in study["clusters"]} == {"selected"}
    assert {i["evidence"] for u, i in study["feature_names"].items() if u in others} == {"limited"}
    assert not any(i["in_catalogue"] for u, i in study["feature_names"].items() if u in others)


def test_no_two_controls_show_the_same_text_and_a_shared_name_has_a_cue():
    registry = _all()
    texts = [c["label"].lower() for c in registry["clusters"]]
    assert len(set(texts)) == 1023
    by_name = Counter(c["name"].lower() for c in registry["clusters"])
    example = {r["unit"]: str(r.get("example", "")).strip() for r in RAW["features"]}
    shared = plain = 0
    for c in registry["clusters"]:
        unit = c["neuron_ids"][0]
        if by_name[c["name"].lower()] == 1:
            assert c["label"] == c["name"]
            plain += 1
        elif example.get(unit):
            assert c["label"] == "%s · e.g. %s" % (c["name"], example[unit])  # a feature with an example keeps it
            shared += 1
        else:
            assert c["label"] == "%s · feature %d" % (c["name"], unit)  # else its feature number
            shared += 1
    assert plain + shared == 1023 and shared > 0 and any(" · feature " in c["label"] for c in registry["clusters"])


def test_loading_fails_loudly_when_two_controls_would_show_the_same_text(tmp_path, monkeypatch):
    raw = json.loads(json.dumps(RAW))
    rows, others = raw["features"][:3], {}
    rows[0]["label"] = rows[1]["label"] = "Same Name"
    rows[0]["example"] = rows[1]["example"] = "Heat (1995)"  # the same name and the same example: the same text
    raw["features"], raw["count"], raw["other_names"] = rows, 3, others
    (tmp_path / "intervention_aware_TopKSAE-1024.json").write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(reg, "slider_pool_path", lambda pool, model_id=None: str(tmp_path / ("%s_%s.json" % (pool, model_id))))
    monkeypatch.setattr(reg, "INTERVENTION_AWARE_ALL_CACHE", {})
    with pytest.raises(RuntimeError, match="would show the same text"):
        reg.load_intervention_aware_all_catalogue(MODEL)
    # and an unnamed feature is never offered
    rows[1]["label"] = "Other Name"
    raw["other_names"] = {"900": {"label": "  ", "description": "no name"}, "901": {"label": "Named", "description": "x"}}
    (tmp_path / "intervention_aware_TopKSAE-1024.json").write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(reg, "INTERVENTION_AWARE_ALL_CACHE", {})
    got = reg.load_intervention_aware_all_catalogue(MODEL)
    assert {c["cluster_id"] for c in got["clusters"]} == {"feature_%d" % r["unit"] for r in rows} | {"feature_901"}


# -- the study's own catalogue is untouched ----------------------------------------------------------------------------

#: digests taken with the code before this pool existed (HEAD e95ea00), on the seeded synthetic codes of slider_pool_env
GOLDEN = {
    "features": "e2f63bc949da60276673c1e396e0fcdaeb001c58f5abef749736f208c9010fb9",
    "catalog": "27ef079735f67d936fe14e650586e941112d53b7a630dc6b88186963d67a427f",
    "search_dra": "6281f493e8835d887db054076ecaa228e9ff4d6e472dd1f2be5067609c9b70a0",
    "search_horror": "a36b995eafafb037fe3c60d0bb9707d0e7c1d82fd12e457b4f18846e3bbfd049",
    "search_space": "7f9a22807b760840d4eeb1ffa009da81adeb6c837f55babadb14368d215b164f",
    "search_ac": "21239f6a459bc1771199f071c38bd259b4417609211ec8cc6af50fa6563dba78",
    "first1": "228c79708093572e2cc9935520d2bc1f6ac534b8493612435da906dcf7aa9f3d",
    "first2": "73d5c6ad9e6d9caeeb7287955efb6ccded6e21afe1a9eca850663580f6bfd11c",
}


def _with_the_earlier_text(rows):
    """Every slider shows an example movie since 2026-12-14 (the supervisor's feedback). With the text of before put back
    (the movie only beside a shared name: the registry's "rule_text") the rows are those the digests were taken from: the
    same sliders in the same order with the same values, and nothing but the shown text differs."""
    text = {c["cluster_id"]: c["rule_text"] for c in reg.load_semantic_clusters(MODEL, CATALOGUE_INTERVENTION_AWARE)["clusters"]}
    assert rows and all(" · e.g. " in r["label"] and r["label"].startswith(text[str(r["id"])]) for r in rows)
    return [dict(r, label=text[str(r["id"])]) for r in rows]


def test_the_first_screen_and_the_search_of_the_study_catalogue_are_unchanged(monkeypatch, tmp_path):
    pages = _page_and_search("real", monkeypatch, tmp_path / "study", dict(SETTINGS, slider_pool="intervention_aware"))
    for phase, (features, catalog, found) in pages.items():
        assert env.digest(_with_the_earlier_text(features)) == GOLDEN["features"], phase
        assert env.digest(_with_the_earlier_text(catalog)) == GOLDEN["catalog"], phase
        assert not any("evidence" in row for row in features + catalog)  # no mark data anywhere in the study's rows
        for q, rows in found.items():
            assert env.digest(_with_the_earlier_text(rows)) == GOLDEN["search_" + q], (phase, q)
    env.install(monkeypatch, codes=env.real_codes(), item_ids=env.REAL_ITEMS)
    conf = {"slider_pool": "intervention_aware", "num_sliders": 16}
    for name, picks in (("first1", env.REAL_ITEMS[10:15]), ("first2", env.REAL_ITEMS[200:207])):
        got = F.personalized_features(selected_movies=picks, model_id=MODEL, num_sliders=16,
                                      pool=slider_pool_of(conf, S_MODEL), catalogue=concept_catalogue_of(conf))
        assert env.digest(_with_the_earlier_text(got)) == GOLDEN[name]


# -- the first screen, the search and the page -------------------------------------------------------------------------


def _first_screen(monkeypatch, picks):
    env.install(monkeypatch, codes=env.real_codes(), item_ids=env.REAL_ITEMS)
    return F.personalized_features(selected_movies=picks, model_id=MODEL, num_sliders=16,
                                   pool=slider_pool_of(CONF, S_MODEL), catalogue=concept_catalogue_of(CONF))


def test_the_personalised_first_screen_has_16_different_features_and_marks_the_limited_ones(monkeypatch):
    limited = {c["cluster_id"] for c in _all()["clusters"] if reg.has_limited_evidence(c)}
    seen_limited = 0
    for picks in (env.REAL_PICKS, env.REAL_ITEMS[10:15], env.REAL_ITEMS[200:207]):
        features = _first_screen(monkeypatch, picks)
        assert len(features) == 16 and len({str(f["id"]) for f in features}) == 16
        assert len({f["label"].lower() for f in features}) == 16  # no two sliders on the screen read the same
        for f in features:
            assert (f.get("evidence") == "limited") is (f["id"] in limited) and f.get("evidence") in (None, "limited")
        seen_limited += sum(f["id"] in limited for f in features)
    assert seen_limited > 0  # the 567 do reach the first screen


def test_the_page_and_the_search_offer_all_1023_and_say_which_names_are_marked(monkeypatch, tmp_path):
    pages = _page_and_search("real", monkeypatch, tmp_path / "all", dict(SETTINGS, slider_pool="intervention_aware_all"))
    limited = {c["cluster_id"] for c in _all()["clusters"] if reg.has_limited_evidence(c)}
    for phase in (0, 1, 2):
        features, catalog, found = pages[phase]
        assert len(catalog) == 1023 and {c["id"] for c in catalog} == {c["cluster_id"] for c in _all()["clusters"]}
        assert {c["id"] for c in catalog if c.get("evidence") == "limited"} == limited
        assert all(c["name"] and c["label"].startswith(c["name"]) for c in catalog)
        assert all((r.get("evidence") == "limited") is (r["id"] in limited) for rows in found.values() for r in rows)
        assert any(found.values())
    # the search matches the name, not the cue: "feature" finds no control only because of its number
    for row in pages[0][1]:
        if " · feature " in row["label"]:
            assert " · feature " not in row["name"]


def test_the_page_context_lists_the_marked_controls_and_the_study_lists_none(monkeypatch, tmp_path):
    from flask import session

    from server.plugins.steering.service import session_controller as sc
    from tests._minimal_app import make_app
    from server.plugins.steering.plugin import bp as steering_bp
    from server.plugins.utils import data_loading
    from tests.plugins.steering.test_slider_pool import Loader

    env.install(monkeypatch, codes=env.real_codes(), item_ids=env.REAL_ITEMS)
    monkeypatch.setattr(data_loading, "load_ml_dataset", lambda *a, **kw: Loader())
    out = {}
    for pool in ("intervention_aware", "intervention_aware_all"):
        (tmp_path / pool).mkdir()
        app = make_app(tmp_path / pool, settings=dict(SETTINGS, slider_pool=pool))
        app.register_blueprint(steering_bp)
        with app.test_request_context("/"):
            session.update({"user_study_id": 1, "current_phase": 0, "approach_order": [0, 1, 2],
                            "elicitation_selected_movies": list(env.REAL_PICKS), "iteration": 1})
            out[pool] = sc.build_steering_page_context(lambda conf: (1280, 720, ""), lambda conf, i: False)["limited_name_ids"]
    assert out["intervention_aware"] == []
    assert len(out["intervention_aware_all"]) == 567


# -- what stays as it was ------------------------------------------------------------------------------------------------


def test_the_default_the_presets_and_the_study_configuration_do_not_use_the_pool():
    assert DEFAULT_SLIDER_POOL == "all" and normalize_slider_pool("Intervention_Aware_All") == "intervention_aware_all"
    assert concept_catalogue_of({"slider_pool": "intervention_aware_all"}) == CATALOGUE_INTERVENTION_AWARE_ALL
    assert slider_pool_of({"slider_pool": "intervention_aware_all"}, S_MODEL) is None  # every control of its catalogue
    assert normalize_study_config({})["slider_pool"] == "all"
    assert all(p["config"].get("slider_pool") != "intervention_aware_all" for p in load_study_presets())
    from pathlib import Path

    for path in (Path(FILE).parents[3] / "qa/configs").glob("*.json"):
        assert json.loads(path.read_text(encoding="utf-8")).get("slider_pool") != "intervention_aware_all", path.name
    assert study_setup_lines({"slider_pool": "intervention_aware_all", "steering_mode": "sliders"})[0] == (
        "Slider catalogue: experimental, all 1,023 named SAE features, 567 with limited naming evidence")


def test_the_form_offers_the_pool_as_one_switch_that_is_off():
    """The experimental pool is one switch under the feature catalogue ("Include experimental features"), off for a
    new study; the fixed design then stores this pool and changes nothing else (author, 2026-12-13)."""
    switch = FORM_SRC[FORM_SRC.index('id="experimental-row"'):FORM_SRC.index('<div class="groups">')]
    assert '<input type="checkbox" id="include-experimental" role="switch">' in switch  # no "checked": off
    assert "Include experimental features" in switch and "with less reliable names" in switch
    # the pool's key is written in one place only: the function that builds the posted config
    assert 'value="intervention_aware_all"' not in FORM_SRC and 'data-pool="intervention_aware_all"' not in FORM_SRC
    assert "{{ experimental_pool_label }}" not in FORM_SRC


def test_the_switch_changes_the_catalogue_of_the_posted_study_and_nothing_else():
    import shutil

    if shutil.which("node") is None:
        pytest.skip("node not installed")
    from tests.plugins.steering.test_every_approach_renders_its_control import THREE_WAY, _run_form_js

    got = _run_form_js(
        "const preset = { id: 'three-way-study', config: BASE };"
        "const on = Object.assign(defaultForm(BASE), { slider_pool: 'intervention_aware_all' });"
        "console.log(JSON.stringify({"
        " off: studyConfigOf('three-way-study', preset, BASE, defaultForm(BASE), {}),"
        " on: studyConfigOf('three-way-study', preset, BASE, on, {}),"
        " custom_on: studyConfigOf('custom', preset, BASE, on, {}) }))")
    assert got["off"] == THREE_WAY
    assert got["on"] == dict(THREE_WAY, slider_pool="intervention_aware_all") == got["custom_on"]
