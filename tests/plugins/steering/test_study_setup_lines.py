"""The researcher's pages say what a study was set up with, read from its stored configuration: the slider catalogue
with its size, the step, and whether a goal is asked (study_presets.study_setup_lines; the study's results page and the
list of studies show the lines). Runs without torch."""

import json
import sys
import types
from pathlib import Path

import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.persistence.base_models import UserStudy  # noqa: E402
from server.plugins.steering.study_presets import study_setup_lines  # noqa: E402
from tests._minimal_app import make_app  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[3] / "qa/configs"


def _conf(name):
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def test_the_study_configuration_is_shown_with_the_456_feature_catalogue():
    assert study_setup_lines(_conf("study_s_t_c_feature.json")) == [
        "Slider catalogue: 456 SAE features, intervention-aware names",
        "Step: SAE feature step",
        "Goal: not asked",
        "Recommended movies: only movies with reviews, in every approach",
    ]


def test_the_earlier_catalogues_and_the_centroid_step_are_named_as_such():
    earlier = study_setup_lines(_conf("study_s_t_c_feature_224.json"))
    assert earlier[0] == "Slider catalogue: earlier catalogue, 224 grouped concepts without a mixed feature"
    assert earlier[1:] == ["Step: SAE feature step", "Goal: not asked"]
    centroid = study_setup_lines(_conf("study_s_t_c.json"))
    assert centroid[0].startswith("Slider catalogue: earlier catalogue, 224 grouped concepts")
    assert centroid[1:] == ["Step: Centroid step", "Goal: asked once, before the first approach"]
    every = study_setup_lines(dict(_conf("study_s_t_c.json"), slider_pool="all", goal_scope="block"))
    assert every[0] == "Slider catalogue: earlier catalogue, every one of 668 grouped concepts"
    assert every[2] == "Goal: asked before each approach"


def test_a_study_without_sliders_names_no_catalogue_and_odd_settings_do_not_fail():
    conf = dict(_conf("study_s_t_c_feature.json"))
    conf["models"] = [m for m in conf["models"] if m["id"] != "s"]
    assert study_setup_lines(conf)[0] == "Slider catalogue: none (no approach offers sliders)"
    assert study_setup_lines({})[1:] == ["Step: feature-conditioned", "Goal: not asked"]  # the code's defaults


def test_the_results_page_head_and_the_list_of_studies_carry_the_lines(tmp_path):
    from server.plugins.steering.routes.results.views import study_head

    app = make_app(tmp_path, settings=_conf("study_s_t_c_feature.json"))
    with app.test_request_context("/"):
        study = UserStudy.query.filter_by(guid="g1").first()
        head = study_head(study)
        assert head["setup_lines"][0] == "Slider catalogue: 456 SAE features, intervention-aware names"
        from server.platform.admin.routes import _setup_lines

        assert _setup_lines(study) == head["setup_lines"]
        study.parent_plugin = "fastcompare"
        assert _setup_lines(study) == []

    src = (Path(__file__).resolve().parents[3] / "server/plugins/steering/templates/sae_steering_results.html").read_text(
        encoding="utf-8")
    assert "{% for line in study.setup_lines %}<span>{{ line }}</span>{% endfor %}" in src
    admin = (Path(__file__).resolve().parents[3] / "server/platform/web/templates/administration.html").read_text(
        encoding="utf-8")
    assert 'v-for="line in study.setup_lines"' in admin
