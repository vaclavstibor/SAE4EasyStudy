"""Bug of 2026-11-19: a study made with the simplified create form (6bdaa5c) showed no text box in T.

Evidence (the author's QA database, study 6, guid 1Q-Ac-..., created with the form at 01:42:23 UTC): both
approaches were stored with steering_mode "none" (enabled_modalities ["reset"] and []), because the form's
default for approach B was "none" and text was a separate switch. The steering page then rendered
"This approach uses movie selection only". The walkthrough-made studies (3, 5) from qa/configs/study_s_vs_t.json
were correct.

These tests render the steering page for every approach of every shipped config, of the create form's
one-click preset, and of the form's default custom design: S shows the sliders (and the concept search),
T shows the text box, and "movie selection only" appears only where a config asks for it explicitly.
Runs without torch: jinja2 renders the template; node runs the form's pure functions (skipped without node).
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from server.plugins.steering.study_config import model_page_control, normalize_study_config
from server.plugins.steering.study_presets import load_study_presets
from tests.plugins.steering.test_interface_js_logic import _markup, _render

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = sorted((ROOT / "qa" / "configs").glob("*.json"))
CREATE_FORM = ROOT / "server/plugins/steering/templates/sae_steering_create.html"
CONTROLS = {"sliders", "toggles", "text", "examples"}
NONE_TEXT = "This approach uses movie selection only"

# The stored approaches of the buggy form-made study (copied from the QA database; no participant data).
BUG_STUDY_6_MODELS = [
    {"id": "approach_1", "name": "Approach A", "steering_mode": "none", "enabled_modalities": ["reset"]},
    {"id": "approach_2", "name": "Approach B", "steering_mode": "none", "enabled_modalities": []},
]


def _explicitly_without_control(raw_model):
    if raw_model.get("steering_mode") == "none":
        return True
    mods = raw_model.get("enabled_modalities")
    return mods is not None and not (CONTROLS & set(mods))


def _assert_page_shows_the_control(conf, raw_models, where):
    for raw, model in zip(raw_models, conf["models"]):
        mode, mods = model_page_control(conf, model)
        html = _markup(_render(mode, mods))
        label = f"{where}: approach {model['id']} ({mode})"
        if mode == "none":
            assert _explicitly_without_control(raw), label + " has no control but its config does not ask for that"
            assert NONE_TEXT in html, label
            continue
        assert NONE_TEXT not in html, label
        if mode in ("text", "both"):
            assert 'id="text-input"' in html and 'id="parse-text-btn"' in html, label + ": no text box"
        if mode in ("sliders", "both"):
            assert 'id="feature-search-input"' in html, label + ": no concept search"
            assert 'type="range"' in html and "aria-readonly" not in html, label + ": no movable sliders"
        if mode == "sliders":
            assert 'id="text-input"' not in html, label + ": sliders and text are separate"
        if mode == "text":
            assert 'id="feature-search-input"' not in html, label + ": sliders and text are separate"
        if mode == "examples":  # condition C: the marks on the cards, the bars in the panel, nothing else
            assert 'id="example-bars"' in html, label + ": no bars for the marks"
            assert 'id="text-input"' not in html and 'type="range"' not in html, label + ": C has only the marks"


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_every_shipped_config_renders_each_approachs_control(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    conf = normalize_study_config(raw)
    _assert_page_shows_the_control(conf, raw["models"], path.name)


def test_the_study_configs_controls_are_sliders_then_text():
    raw = json.loads((ROOT / "qa/configs/study_s_vs_t.json").read_text(encoding="utf-8"))
    conf = normalize_study_config(raw)
    assert [model_page_control(conf, m)[0] for m in conf["models"]] == ["sliders", "text"]


def test_the_form_preset_is_the_shipped_study_config_and_renders_s_and_t():
    presets = {p["id"]: p for p in load_study_presets()}
    preset = presets["interface-study"]
    shipped = json.loads((ROOT / preset["source"]).read_text(encoding="utf-8"))
    assert preset["config"] == shipped and preset["source"] == "qa/configs/study_s_vs_t.json"
    conf = normalize_study_config(preset["config"])
    assert [model_page_control(conf, m)[0] for m in conf["models"]] == ["sliders", "text"]
    _assert_page_shows_the_control(conf, preset["config"]["models"], "preset")


def test_the_bug_config_renders_movie_selection_only_and_is_flagged_as_explicit():
    """Documents the cause: the stored config itself said 'none' for both approaches."""
    conf = normalize_study_config({"comparison_mode": "sequential", "models": BUG_STUDY_6_MODELS})
    for model in conf["models"]:
        mode, mods = model_page_control(conf, model)
        assert mode == "none"
        assert NONE_TEXT in _markup(_render(mode, mods))


# ---- the create form's own JavaScript (pure functions cut out of the template) ----

FORM_SRC = CREATE_FORM.read_text(encoding="utf-8")


def _js_block(pattern):
    m = re.search(pattern, FORM_SRC, re.M)
    assert m, pattern
    i = m.end() - 1
    opener = FORM_SRC[i]
    closer = {"{": "}", "[": "]"}[opener]
    depth = 0
    for j in range(i, len(FORM_SRC)):
        depth += {opener: 1, closer: -1}.get(FORM_SRC[j], 0)
        if depth == 0:
            end = j + 1
            return FORM_SRC[m.start():end] + (";" if not FORM_SRC[m.start():end].startswith("function") else "")
    raise AssertionError("unbalanced " + pattern)


def _form_function(name):
    return _js_block(r"^ {8}(?:async )?function %s\([^)]*\) \{" % re.escape(name))


def _form_const(name):
    return _js_block(r"^ {8}const %s = [\[{]" % re.escape(name))


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

FORM_PURE = (
    [_form_const(n) for n in ("DEFAULT_QUESTIONNAIRES", "PRIMARY_CONTROLS", "PRIMARY_MODALITIES", "LEGACY_CONTROLS")]
    + [
        _form_function(n)
        for n in (
            "defaultPhaseQuestionnaire", "deriveSteeringModeFromModalities", "defaultSelectionSignalWeight",
            "normalizeApproachControls", "deriveEnabledModalities", "approachLabel", "defaultSteeringMode",
            "createApproach", "approachToModel", "approachesWithoutControl", "presetStudyConfig",
        )
    ]
)


def _run_form_js(body):
    script = "\n".join(FORM_PURE) + "\nfunction preferredTopKModelId() { return 'TopKSAE-1024'; }\n" + body
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30)
    return json.loads(out.stdout)


@needs_node
def test_the_forms_default_custom_design_is_sliders_then_text_never_none():
    models = _run_form_js(
        "console.log(JSON.stringify([0, 1, 2].map(i => approachToModel(createApproach(i), i))))"
    )
    assert [m["steering_mode"] for m in models] == ["sliders", "text", "text"]
    assert models[0]["enabled_modalities"] == ["sliders", "reset"]
    assert models[1]["enabled_modalities"] == ["text", "reset"] and models[1]["text_evidence"] == "text-bridge"
    assert {m["selection_signal_weight"] for m in models} == {0.25}
    conf = normalize_study_config({"comparison_mode": "sequential", "models": models})
    _assert_page_shows_the_control(conf, models, "form default")


@needs_node
def test_the_form_flags_an_approach_without_control():
    names = _run_form_js(
        "const a = [createApproach(0), createApproach(1)];"
        "a[1].enabled_modalities = []; a[1].steering_mode = 'none';"
        "console.log(JSON.stringify(approachesWithoutControl(a.map(approachToModel))))"
    )
    assert names == ["Approach B"]


@needs_node
def test_the_forms_preset_path_sends_the_shipped_config_plus_the_completion_code():
    preset = {p["id"]: p for p in load_study_presets()}["interface-study"]
    sent = _run_form_js(
        "const preset = %s; console.log(JSON.stringify(presetStudyConfig(preset, {prolific_code: 'C0DE'})))"
        % json.dumps(preset)
    )
    assert sent.pop("prolific_code") == "C0DE"
    assert sent == preset["config"]


def test_the_form_keeps_legacy_controls_grouped_and_collapsed():
    assert '<details class="custom-design mb-4" id="custom-design">' in FORM_SRC
    assert '<summary>Advanced and legacy settings</summary>' in FORM_SRC
    assert "['none', 'Movie selection only (no control)']" in FORM_SRC
    # the primary choice offers only the two study controls
    assert "['sliders', 'Sliders'],\n                                ['text', 'Text']" in FORM_SRC


@needs_node
def test_the_create_forms_script_is_valid_javascript(tmp_path):
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(CREATE_FORM.parent)))
    env.globals["url_for"] = lambda endpoint, **kw: "/" + endpoint
    env.globals["csrf_token"] = lambda: "tok"
    html = env.get_template(CREATE_FORM.name).render(title="Create", create="Create", cancel="Cancel")
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    path = tmp_path / "form.js"
    path.write_text("\n;\n".join(scripts), encoding="utf-8")
    subprocess.run(["node", "--check", str(path)], check=True, capture_output=True, timeout=30)
