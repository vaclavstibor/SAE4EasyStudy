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

from server.plugins.steering.study_config import config_errors, model_page_control, normalize_study_config
from server.plugins.steering.study_presets import load_study_presets
from tests.plugins.steering.test_interface_js_logic import _markup, _render

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = sorted((ROOT / "qa" / "configs").glob("*.json"))
CREATE_FORM = ROOT / "server/plugins/steering/templates/sae_steering_create.html"
CONTROLS = {"sliders", "toggles", "text", "examples"}
NONE_TEXT = 'data-kind="N"'   # the frame marks a page without a control (its instruction is then "Press the button to get your next list.")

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


def test_the_form_presets_are_the_shipped_configs_in_order_and_render_their_controls():
    """The three-way study first (the December study: the SAE feature step with the intervention-aware slider
    catalogue), then the two-way one (id kept); each is its file exactly."""
    presets = load_study_presets()
    assert [p["id"] for p in presets] == ["three-way-study", "interface-study"]
    assert [p["source"] for p in presets] == ["qa/configs/study_s_t_c_feature.json", "qa/configs/study_s_vs_t.json"]
    assert [p["design"] for p in presets] == ["3 approaches: sliders, text, examples", "2 approaches: sliders, text"]
    for preset in presets:
        shipped = json.loads((ROOT / preset["source"]).read_text(encoding="utf-8"))
        assert preset["config"] == shipped
        conf = normalize_study_config(preset["config"])
        _assert_page_shows_the_control(conf, preset["config"]["models"], preset["id"])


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
    [_form_const(n) for n in ("CONTROLS", "CONTROL_WORDS", "CONTROL_IDS", "CONTROL_NAMES", "INTERFACE_NAMES",
                              "QUESTIONNAIRES", "STRATEGY_NAMES", "TEXT_METHOD_NAMES", "RECRUITMENT_KEYS", "NUMBER_WORDS")]
    + [
        _form_function(n)
        for n in (
            "clone", "showsNames", "approachLabel", "isTextControl", "designWords", "modelTemplates", "defaultControl", "nextId",
            "defaultFinalQuestionnaire", "minWindowMessage", "goalOf", "defaultForm", "resizeForm", "customStudyConfig",
            "withRecruitment", "presetStudyConfig", "studyConfigOf", "approachesWithoutControl",
            # the questionnaire switch of the custom design (2026-11-28): the same for every approach / one each
            "questionnaireModeOf", "approachQuestionnaire", "removeApproach", "statementCount", "pastedQuestionnaireFile",
            # what the page shows of the config it posts (2026-12-13: tests/plugins/steering/test_create_form_structure.py)
            "listSizeMessage", "capitalize", "countWords", "interfaceWords", "configSummary", "catalogueWords",
            "questionnaireWords", "summaryNote", "recruitmentWords", "advancedWords", "legacyWords", "stableJson",
            "sameStudy", "summaryLine",
        )
    ]
)
THREE_WAY = json.loads((ROOT / "qa/configs/study_s_t_c_feature.json").read_text(encoding="utf-8"))
TWO_WAY = json.loads((ROOT / "qa/configs/study_s_vs_t.json").read_text(encoding="utf-8"))


def _run_form_js(body):
    script = "\n".join(FORM_PURE) + "\nconst BASE = %s; const TWO = %s;\n" % (json.dumps(THREE_WAY), json.dumps(TWO_WAY)) + body
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30)
    return json.loads(out.stdout)


@needs_node
def test_an_untouched_custom_design_is_the_three_way_study():
    sent = _run_form_js("console.log(JSON.stringify(customStudyConfig(BASE, defaultForm(BASE), {})))")
    assert sent == THREE_WAY
    conf = normalize_study_config(sent)
    assert [model_page_control(conf, m)[0] for m in conf["models"]] == ["sliders", "text", "examples"]
    _assert_page_shows_the_control(conf, sent["models"], "form default")
    # the block questionnaire after every approach, clicks included; the ranks at the end
    assert {m["phase_questionnaire_file"] for m in sent["models"]} == {"sae_interface_study_block_questionnaire.html"}
    assert sent["questionnaire_file"] == "sae_interface_study_final_questionnaire_ranks.html"


@needs_node
def test_two_approaches_take_the_two_way_questionnaire_intro_and_time():
    sent = _run_form_js(
        "const f = resizeForm(defaultForm(BASE), 2, modelTemplates(BASE), {3: BASE, 2: TWO});"
        "console.log(JSON.stringify(customStudyConfig(BASE, f, {})))")
    assert [(m["id"], m["steering_mode"]) for m in sent["models"]] == [("s", "sliders"), ("t", "text")]
    assert sent["questionnaire_file"] == "sae_interface_study_final_questionnaire.html"
    assert sent["text_overrides"]["study_intro"] == TWO_WAY["text_overrides"]["study_intro"]
    assert sent["time_estimate"] == TWO_WAY["time_estimate"] and sent["approach_count"] == 2
    # the two-way final page asks about "Approach A" and "Approach B": such a study shows letters, not names (2026-12-28)
    assert THREE_WAY["approach_naming"] == "names" and "approach_naming" not in sent
    assert config_errors(sent) == []
    # what the form says otherwise stays as in the three-way study (its options are the custom design's defaults)
    for key in ("slider_pool", "show_steering_history", "recall_steering_line", "text_examples", "selection_signal_weight"):
        assert sent[key] == THREE_WAY[key], key
    _assert_page_shows_the_control(normalize_study_config(sent), sent["models"], "two approaches")


@needs_node
def test_every_control_of_the_form_makes_an_approach_the_steering_page_renders():
    controls = _run_form_js("console.log(JSON.stringify(CONTROLS.map(c => c[0])))")
    assert controls == ["sliders", "text", "examples", "both", "toggles", "none"]
    sent = _run_form_js(
        "const f = resizeForm(defaultForm(BASE), 6, modelTemplates(BASE), {});"
        "CONTROLS.forEach((c, i) => { f.approaches[i].control = c[0]; });"
        "console.log(JSON.stringify(customStudyConfig(BASE, f, {})))")
    models = sent["models"]
    assert [m["steering_mode"] for m in models] == controls
    assert [m["id"] for m in models] == ["s", "t", "c", "st", "g", "n"]
    assert models[3]["enabled_modalities"] == ["sliders", "text", "reset"] and models[3]["text_evidence"] == "text-bridge"
    assert models[4]["enabled_modalities"] == ["toggles", "reset"] and models[5]["enabled_modalities"] == []
    assert models[2]["example_step"] == THREE_WAY["models"][2]["example_step"]  # clicks: the study's frozen step
    assert models[1]["text_bridge"] == THREE_WAY["models"][1]["text_bridge"]  # text: the study's frozen bridge
    assert all(m["phase_questionnaire_file"] == "sae_interface_study_block_questionnaire.html" for m in models)
    _assert_page_shows_the_control(normalize_study_config(sent), models, "every control")


@needs_node
def test_a_second_approach_with_the_same_control_gets_its_own_id():
    sent = _run_form_js(
        "const f = defaultForm(BASE); f.approaches[0].control = 'text'; f.approaches[2].control = 'sliders';"
        "console.log(JSON.stringify(customStudyConfig(BASE, f, {}).models.map(m => [m.id, m.steering_mode])))")
    assert sent == [["t2", "text"], ["t", "text"], ["s", "sliders"]]


@needs_node
def test_the_form_flags_an_approach_without_control():
    names = _run_form_js(
        "const f = defaultForm(BASE); f.approaches[1].control = 'none'; f.approaches[1].name = 'Baseline';"
        "console.log(JSON.stringify(approachesWithoutControl(customStudyConfig(BASE, f, {}).models)))")
    assert names == ["Baseline"]


@needs_node
@pytest.mark.parametrize("preset_id", ["three-way-study", "interface-study"])
def test_the_forms_preset_path_sends_the_shipped_config_plus_the_recruitment_fields(preset_id):
    preset = {p["id"]: p for p in load_study_presets()}[preset_id]
    plain, full = _run_form_js(
        "const preset = %s; console.log(JSON.stringify([presetStudyConfig(preset, {prolific_code: '', study_name: ''}),"
        " presetStudyConfig(preset, {prolific_code: 'C0DE', study_name: 'Pilot'})]))" % json.dumps(preset))
    assert plain == preset["config"]  # nothing is added when the fields are empty
    assert full.pop("prolific_code") == "C0DE" and full.pop("study_name") == "Pilot"
    assert full == preset["config"]


def test_the_study_name_is_read_by_no_server_code():
    """study_name (the form's "only you see it" name) never changes behaviour: no server module reads it."""
    readers = [p for p in (ROOT / "server").rglob("*.py") if "study_name" in p.read_text(encoding="utf-8", errors="ignore")]
    assert readers == []


def test_the_two_shipped_designs_are_what_the_form_starts_from():
    """What the form's two starting points hold (the fixed design and the earlier two-interface study), and that the
    form itself no longer explains the history of the study (2026-12-13: it serves creating studies)."""
    assert THREE_WAY["reranking_strategy"] == "latent-feature"  # the select's first option, "SAE feature step"
    assert THREE_WAY["step_per_action"] is True and THREE_WAY["slider_step_norm"] == 0.1322625
    assert TWO_WAY["reranking_strategy"] == "latent-centroid"  # "Centroid step (direct latent step)"
    for conf in (THREE_WAY, TWO_WAY):
        assert {m["text_evidence"] for m in conf["models"] if m["steering_mode"] == "text"} == {"text-bridge"}
        assert conf["num_iterations"] == 3 and conf["num_recommendations"] == 20
    assert THREE_WAY["selection_signal_weight"] == 0 and TWO_WAY["selection_signal_weight"] == 0.25
    assert {m["selection_signal_weight"] for m in THREE_WAY["models"]} == {0}
    assert {m["selection_signal_weight"] for m in TWO_WAY["models"]} == {0.25}
    assert THREE_WAY["slider_pool"] == "intervention_aware" and THREE_WAY["require_goal"] is False  # no goal step (author, 2026-12-13)
    assert (THREE_WAY["show_steering_history"], THREE_WAY["recall_steering_line"], THREE_WAY["text_examples"]) == (
        False, True, False)
    assert (THREE_WAY["min_resolution_width"], THREE_WAY["min_resolution_height"]) == (1280, 600)
    flat = re.sub(r"\s+", " ", FORM_SRC)
    for option in ('<option value="latent-feature" selected>SAE feature step</option>',
                   '<option value="latent-centroid">Centroid step (direct latent step)</option>',
                   '<option value="text-bridge" selected>Text bridge</option>'):
        assert option in flat, option
    # no history of the research, no dates, no statement about which earlier study used what
    for gone in ("The December study", "approved on 18 November", "Both interface studies use", "two-way study uses 0.25",
                 "The three-way study:", "No effect since", "the thesis uses 0.25", "never both", "equations.md",
                 "settings frozen by the thesis", "needs the centroid or encoder step", "kept for stored studies"):
        assert gone not in flat, gone


@needs_node
def test_the_window_message_of_the_three_way_study_is_the_forms_own_wording():
    msg = _run_form_js("console.log(JSON.stringify(minWindowMessage(1280, 600)))")
    assert msg == THREE_WAY["min_resolution_error"]


def test_the_form_keeps_old_settings_in_one_collapsed_block():
    assert FORM_SRC.count('<details class="legacy-settings') == 1
    assert '<span class="g-title">Legacy configurations</span>' in FORM_SRC
    assert "Legacy control" not in FORM_SRC and "Legacy: show a reset button" not in FORM_SRC
    assert '<div id="custom-design" hidden>' in FORM_SRC  # shown only when "Custom configuration" is chosen
    legacy = FORM_SRC[FORM_SRC.index('<details class="legacy-settings'):]
    legacy = legacy[:legacy.index("</details>")]
    assert " open" not in legacy.split(">", 1)[0]  # collapsed until opened
    for field in ("sae-model", "interaction-mode", "feature-selection", "comparison-mode", "toggle-weight",
                  "text-composition", "text-top-k", "reset-button", "text-suggestions", "examples-from-selection"):
        assert 'id="%s"' % field in legacy, field


@needs_node
def test_the_administration_page_names_each_study_by_its_design():
    """administration.html: a study's design in words is the create form's (study_presets.design_words), its name
    (settings.study_name) comes first when set, the participant count is singular or plural, one status per study."""
    from server.plugins.steering.study_presets import CONTROL_WORDS, design_words

    src = (ROOT / "server/platform/web/templates/administration.html").read_text(encoding="utf-8")
    script = re.findall(r"<script>(.*?)</script>", src, flags=re.S)[-1]
    one_model = {"models": [{"id": "x"}]}  # no steering_mode: the default control, sliders
    body = """
    const m = OPTS.methods, call = (f, ...a) => m[f].apply(m, a);
    const study = (conf, extra) => Object.assign({parent_plugin: 'sae_steering', settings: JSON.stringify(conf)}, extra || {});
    console.log(JSON.stringify({
      words: CONTROL_WORDS,
      designs: [%s, %s, %s].map(c => call('studyDesign', study(c))),
      names: [call('studyName', study(%s)), call('studyName', study(Object.assign({study_name: 'Pilot'}, %s)))],
      people: [0, 1, 2].map(n => call('participantText', n)),
      status: [{initialized: true, active: true}, {initialized: true, active: false}, {initialized: false},
               {initialized: true, active: true, error: 'x'}].map(s => call('statusOf', s).text),
    }))""" % (json.dumps(THREE_WAY), json.dumps(TWO_WAY), json.dumps(one_model), json.dumps(THREE_WAY),
              json.dumps(TWO_WAY))
    js = "const window = {}; let OPTS; function Vue(options) { OPTS = options; }\n" + script + body
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True, timeout=30).stdout)
    assert out["words"] == CONTROL_WORDS
    assert out["designs"] == [design_words(THREE_WAY), design_words(TWO_WAY), design_words(one_model)] == [
        "3 approaches: sliders, text, examples", "2 approaches: sliders, text", "1 approach: sliders"]
    assert out["names"] == ["3 approaches: sliders, text, examples", "Pilot"]
    assert out["people"] == ["no participants yet", "1 participant", "2 participants"]
    # "Closed" is true since the steering study's own join refuses new participants of a deactivated study
    assert out["status"] == ["Open", "Closed", "Setting up", "Error"]


@needs_node
def test_the_create_forms_script_is_valid_javascript(tmp_path):
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(CREATE_FORM.parent)), autoescape=True)
    env.globals["url_for"] = lambda endpoint, **kw: "/" + endpoint
    env.globals["csrf_token"] = lambda: "tok"
    env.filters["tojson"] = lambda v: __import__("markupsafe").Markup(json.dumps(v))
    html = env.get_template(CREATE_FORM.name).render(cancel="Cancel", presets=load_study_presets(),
                                                     slider_pool_sizes={"all": 668, "not_mixed": 224})
    # two design choices: the fixed design (chosen) and the custom configuration
    assert html.count('<input type="radio" name="study-design"') == 2 and 'value="three-way-study" checked' in html
    assert 'name="study-design" value="custom"' in html and 'value="interface-study"' not in html
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    path = tmp_path / "form.js"
    path.write_text("\n;\n".join(scripts), encoding="utf-8")
    subprocess.run(["node", "--check", str(path)], check=True, capture_output=True, timeout=30)


# ---- the questionnaire switch of the custom design (2026-11-28) ---------------------------------------------------

@needs_node
def test_the_same_questionnaire_for_every_approach_is_the_default_and_stores_todays_settings():
    """Both presets have one block questionnaire for every approach: the form opens on "The same for every approach"
    and, untouched, sends each config exactly (no new settings key)."""
    got = _run_form_js("""
        const f3 = defaultForm(BASE), f2 = defaultForm(TWO);
        console.log(JSON.stringify({modes: [f3.questionnaire_mode, f2.questionnaire_mode],
            shared: f3.shared_questionnaire, three: customStudyConfig(BASE, f3, {}), two: customStudyConfig(TWO, f2, {})}))""")
    assert got["modes"] == ["same", "same"] and got["shared"] == "sae_interface_study_block_questionnaire.html"
    assert got["three"] == THREE_WAY
    assert got["two"] == TWO_WAY  # the earlier two-interface study (loaded in Legacy configurations): its file exactly


@needs_node
def test_a_different_questionnaire_per_approach_lands_on_its_approach():
    got = _run_form_js("""
        const f = defaultForm(BASE);
        f.questionnaire_mode = 'each';
        f.approaches[1].questionnaire = 'sae_explicit_feedback_approach_questionnaire.html';
        f.approaches[2].questionnaire = 'abc_pasted_questionnaire.html';
        const each = customStudyConfig(BASE, f, {});
        f.questionnaire_mode = 'same';            // back to one for all: the shared one, everywhere
        const same = customStudyConfig(BASE, f, {});
        const g = defaultForm(BASE);              // one shared choice reaches every approach
        g.shared_questionnaire = 'sae_implicit_feedback_approach_questionnaire.html';
        console.log(JSON.stringify([each, same, customStudyConfig(BASE, g, {})].map(c =>
            [c.models.map(m => [m.id, m.phase_questionnaire_file]), c.questionnaire_file])))""")
    each, same, shared = got
    assert each[0] == [["s", "sae_interface_study_block_questionnaire.html"],
                       ["t", "sae_explicit_feedback_approach_questionnaire.html"], ["c", "abc_pasted_questionnaire.html"]]
    assert [f for _, f in same[0]] == ["sae_interface_study_block_questionnaire.html"] * 3
    assert [f for _, f in shared[0]] == ["sae_implicit_feedback_approach_questionnaire.html"] * 3
    assert each[1] == same[1] == shared[1] == THREE_WAY["questionnaire_file"]  # the end of the study is untouched


@needs_node
def test_removing_an_approach_keeps_the_others_and_the_defaults_follow_the_count():
    got = _run_form_js("""
        const f = removeApproach(defaultForm(BASE), 1, modelTemplates(BASE), {3: BASE, 2: TWO});
        const c = customStudyConfig(BASE, f, {});
        console.log(JSON.stringify([c.models.map(m => [m.id, m.steering_mode]), c.questionnaire_file, c.approach_count]))""")
    assert [mode for _, mode in got[0]] == ["sliders", "examples"] and got[2] == 2
    assert got[1] == TWO_WAY["questionnaire_file"]  # two approaches: the two-way comparison at the end


@needs_node
def test_a_pasted_questionnaire_becomes_a_file_and_is_counted_like_the_server_counts():
    from server.plugins.steering.routes.admin import statement_count

    block = (ROOT / "server/static/questionnairs/sae_interface_study_block_questionnaire.html").read_text(encoding="utf-8")
    got = _run_form_js("console.log(JSON.stringify([statementCount(%s), pastedQuestionnaireFile('<p>x</p>')]))"
                       % json.dumps(block))
    assert got[0] == statement_count(block) == 13
    assert got[1] == {"name": "pasted_questionnaire.html", "type": "text/html", "text": "<p>x</p>"}
