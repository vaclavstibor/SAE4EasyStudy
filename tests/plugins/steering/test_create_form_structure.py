"""The create form after its simplification (author, 2026-12-13): what a researcher sees and what gets stored.

The administration serves creating studies, not documenting the history of the research:

  * two design choices: Interface comparison (the thesis study, chosen) and Custom configuration; the earlier
    two-interface study is a starting point inside the collapsed Legacy configurations;
  * the page is grouped: study design, configuration summary, approaches, rounds and lists, feature catalogue,
    questionnaires, recruitment and timing, advanced settings, legacy configurations;
  * ONE function builds the config that is posted, and every summary on the page is computed from that config;
  * a setting the base config does not hold is stored only when the researcher changed it;
  * every control of the form is read by the form's script, and no control stands for a setting without effect.

Torch-free: the form's pure functions run in node (as in test_every_approach_renders_its_control.py).
"""
import json
import re
import sys
import types

import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ModuleNotFoundError:
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from tests.plugins.steering.test_every_approach_renders_its_control import (  # noqa: E402
    CREATE_FORM,
    FORM_SRC,
    ROOT,
    THREE_WAY,
    TWO_WAY,
    _run_form_js,
    needs_node,
)

MARKUP, SCRIPT = FORM_SRC.split("<script>", 1)
ADMIN_CSS = (ROOT / "server/static/admin.css").read_text(encoding="utf-8")
STUDIES_PAGE = (ROOT / "server/platform/web/templates/administration.html").read_text(encoding="utf-8")
SIZES = {"intervention_aware": 456, "intervention_aware_all": 1023, "not_mixed": 224, "all": 668}
INFO = {"files": {"sae_interface_study_block_questionnaire.html": 13}, "rankings": 4}


# ---- the structure of the page ---------------------------------------------------------------------------------------

def test_two_design_choices_and_the_thesis_study_is_chosen():
    choices = re.findall(r'<input type="radio" name="study-design" value="([^"]+)"( checked)?', MARKUP)
    assert choices == [("{{ thesis.id }}", " checked"), ("custom", "")]
    card = MARKUP[MARKUP.index('id="study-design-card"'):MARKUP.index('id="summary-card"')]
    assert "Interface comparison" in card and "Custom configuration" in card and "Recommended" in card
    assert "<title>Create study</title>" in MARKUP and "<h1>Create study</h1>" in MARKUP
    # the earlier two-interface study is no card: it is a starting point among the legacy configurations
    assert "interface-study" not in card
    legacy = MARKUP[MARKUP.index('<details class="legacy-settings'):]
    assert 'data-base="interface-study">Two-interface study</button>' in legacy[:legacy.index("</details>")]


def test_the_page_is_grouped_in_the_order_a_study_is_set_up():
    order = ['id="study-design-card"', 'id="summary-card"', 'id="approaches-card"', 'id="rounds-card"',
             'id="catalogue-card"', 'id="group-questionnaires"', 'id="recruitment-card"', 'id="group-advanced"',
             'id="legacy-settings"', 'id="create-study-submit"']
    places = [MARKUP.index(mark) for mark in order]
    assert places == sorted(places)
    titles = [t.strip() for t in re.findall(r"<h2>([^<]+)<", MARKUP) + re.findall(r'<span class="g-title">([^<]+)</span>', MARKUP)]
    assert titles == ["Study design", "Configuration summary", "Approaches", "Rounds and lists", "SAE feature catalogue",
                      "Questionnaires", "Recruitment and timing", "Advanced settings", "Legacy configurations"]
    # the four groups below the catalogue are collapsed; the default design shows only the recruitment group
    groups = re.findall(r"<details class=\"([^\"]+)\" id=\"([^\"]+)\"([^>]*)>", MARKUP)
    assert [g[1] for g in groups] == ["group-questionnaires", "recruitment-card", "group-advanced", "legacy-settings"]
    assert all(" open" not in g[2] for g in groups)
    assert [g[1] for g in groups if "custom-only" not in g[0]] == ["recruitment-card"]
    assert MARKUP.count('id="create-study-submit"') == 1 and ">Create study</button>" in MARKUP


def _rendered_markup():
    """The page as the server renders it (the real presets, the catalogue sizes), without its script."""
    jinja2 = pytest.importorskip("jinja2")
    from server.plugins.steering.study_presets import load_study_presets

    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(CREATE_FORM.parent)), autoescape=True)
    env.globals["url_for"] = lambda endpoint, **kw: "/" + endpoint
    env.globals["csrf_token"] = lambda: "tok"
    env.filters["tojson"] = lambda v: __import__("markupsafe").Markup(json.dumps(v))
    html = env.get_template(CREATE_FORM.name).render(cancel="Cancel", presets=load_study_presets(),
                                                     slider_pool_sizes=SIZES, questionnaire_info=INFO)
    return html.split("<script>", 1)[0]


def _words(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def test_the_form_documents_no_history_and_names_no_configuration_key():
    """The text a researcher reads: no dates, no earlier studies, no key names of the stored config; the earlier
    catalogues are named only inside the collapsed legacy block."""
    html = _rendered_markup()
    legacy_at = html.index('<details class="legacy-settings')
    page, legacy = _words(html[:legacy_at]), _words(html[legacy_at:html.index("</details>", legacy_at)])
    for word in ("2025", "2026", "November", "December", "two-way", "three-way", "slider_pool", "require_goal",
                 "num_iterations", "latent-feature", "text-bridge", "No effect", "frozen", "study uses",
                 "STEERING_TEXT_ENCODER", "equations"):
        assert word not in page and word not in legacy, word
    for word in ("668", "224", "grouped concepts", "Two-interface study"):
        assert word not in page and word in legacy, word
    assert "456" not in page.replace("567", "")  # the catalogue's size is written by the script, from the posted config
    assert "567 additional features with less reliable names." in page
    helps = [_words(m).strip() for m in re.findall(r'class="help"[^>]*>(.*?)</div>', html, flags=re.S)]
    assert helps and max(len(h) for h in helps) <= 150, max(helps, key=len)  # short help lines, not paragraphs


def test_every_control_of_the_form_is_read_by_its_script():
    """No control without effect: each input, select and textarea of the page is named in the script; the two
    settings no page reads any more (history panel, example requests) have no control."""
    ids = set(re.findall(r"<(?:input|select|textarea)\b[^>]*\bid=\"([^\"{]+)\"", MARKUP))
    assert {"num-iterations", "num-recommendations", "grid-rows", "num-sliders", "include-experimental",
            "study-name", "prolific-code", "participants-needed"} <= ids
    unread = sorted(i for i in ids if ("'%s'" % i) not in SCRIPT and ("#%s" % i) not in SCRIPT)
    assert unread == []
    for gone in ('id="show-history"', 'id="text-examples"', 'id="dataset-select"', 'id="base-recommender"',
                 'id="slider-pool"', 'id="require-goal"'):
        assert gone not in MARKUP, gone
    assert "show_steering_history" not in SCRIPT and "text_examples" not in SCRIPT
    # and the server: these two keys are only copied into the export, no page or recommender reads them
    readers = sorted(p.name for p in (ROOT / "server/plugins/steering").rglob("*.py")
                     if re.search(r"show_steering_history|text_examples", p.read_text(encoding="utf-8", errors="ignore")))
    assert readers == ["export_spec.py"]


def test_one_function_builds_the_posted_config_and_the_summaries_read_it():
    assert SCRIPT.count("function currentStudyConfig()") == 1
    refresh = SCRIPT[SCRIPT.index("        function refresh() {"):]
    refresh = refresh[:refresh.index("\n        }\n")]
    assert "const config = currentStudyConfig();" in refresh
    for use in ("configSummary(config)", "summaryNote(config, QUESTIONNAIRE_INFO)", "sameStudy(config, PRESET.config)",
                "recruitmentWords(config)", "advancedWords(config)", "legacyWords(config, POOL_SIZES",
                "questionnaireWords(config, QUESTIONNAIRE_INFO)", "refreshTextStatus(config)"):
        assert use in refresh, use
    submit = SCRIPT[SCRIPT.index("getElementById('create-study-form').addEventListener('submit'"):]
    assert "const config = currentStudyConfig();" in submit and "submitStudyConfig(config)" in submit
    # no second place builds a config for the server
    assert SCRIPT.count("customStudyConfig(") == 2 and SCRIPT.count("presetStudyConfig(") == 2  # definition + studyConfigOf


def test_the_create_bar_is_part_of_the_page_and_the_list_of_studies_fits():
    """The two layout defects of 2026-12-13: a sticky bar covered the last field; the list of studies was cut."""
    rule = re.search(r"\.r-page \.submit \{([^}]*)\}", ADMIN_CSS).group(1)
    assert "sticky" not in rule and "fixed" not in rule
    assert not re.search(r"\.submit[^{]*\{[^}]*position:\s*(sticky|fixed)", ADMIN_CSS)
    assert 'class="panel studies-panel"' in STUDIES_PAGE
    assert re.search(r"\.r-page \.panel\.studies-panel \{[^}]*overflow-x: auto", ADMIN_CSS)
    # the set-up lines have a row of their own, so the columns of a study never grow with them
    assert '<tr class="setup-row"' in STUDIES_PAGE and '<span v-for="line in study.setup_lines">[[ line ]]</span>' in STUDIES_PAGE
    assert re.search(r"\.r-page \.r-table td\.study-cell \{[^}]*white-space: normal", ADMIN_CSS)
    assert 'id="new-steering-study"' in STUDIES_PAGE and ">Create study</a>" in re.sub(r"\s+<", "<", STUDIES_PAGE)


# ---- what is stored, and what the page says about it -------------------------------------------------------------------

@needs_node
def test_the_default_page_posts_the_thesis_file_and_shows_its_values():
    got = _run_form_js("""
        const preset = { id: 'three-way-study', config: BASE };
        const config = studyConfigOf('three-way-study', preset, BASE, defaultForm(BASE), {});
        console.log(JSON.stringify({ config, rows: configSummary(config), note: summaryNote(config, %s),
            same: sameStudy(config, BASE), advanced: advancedWords(config), recruitment: recruitmentWords(config),
            legacy: legacyWords(config, %s, false), line: summaryLine(config.models.length, config.time_estimate) }))"""
                       % (json.dumps(INFO), json.dumps(SIZES)))
    assert got["config"] == THREE_WAY
    assert got["rows"] == [["Steering rounds", "3"], ["Movies per list", "20"], ["Recommendation rows", "2"],
                           ["Visible sliders", "16"], ["Approach order", "Balanced"], ["Participants", "No target"]]
    assert got["note"] == ("Sliders, Text, Examples; 13 statements after each approach, best and worst approach on "
                           "4 criteria at the end; " + THREE_WAY["time_estimate"])
    assert got["same"] is True and got["legacy"] == "Not used"
    assert got["advanced"] == "SAE feature step, text bridge, no goal step"
    assert got["recruitment"] == "No name, no Prolific code, %s, window of at least 1280 × 600" % THREE_WAY["time_estimate"]
    assert got["line"] == "Three approaches, %s per participant" % THREE_WAY["time_estimate"]


@needs_node
def test_the_recruitment_fields_are_stored_and_do_not_make_it_another_study():
    got = _run_form_js("""
        const preset = { id: 'three-way-study', config: BASE };
        const r = { prolific_code: 'C123', study_name: 'Pilot', participants_needed: '60' };
        const config = studyConfigOf('three-way-study', preset, BASE, defaultForm(BASE), r);
        const on = Object.assign(defaultForm(BASE), { slider_pool: 'intervention_aware_all' });
        console.log(JSON.stringify({ config, rows: configSummary(config), same: sameStudy(config, BASE),
            recruitment: recruitmentWords(config),
            experimental: sameStudy(studyConfigOf('three-way-study', preset, BASE, on, r), BASE) }))""")
    assert got["config"] == dict(THREE_WAY, prolific_code="C123", study_name="Pilot", participants_needed=60)
    assert got["rows"][-1] == ["Participants", "60"] and got["same"] is True
    assert got["recruitment"].startswith("“Pilot”, Prolific code set, ")
    assert got["experimental"] is False  # the switch is a different study: the tag says so


@needs_node
def test_the_catalogue_block_names_each_pool_and_marks_the_earlier_ones_as_legacy():
    got = _run_form_js("console.log(JSON.stringify(['intervention_aware', 'intervention_aware_all', 'not_mixed', 'all']"
                       ".map(pool => catalogueWords(pool, %s))))" % json.dumps(SIZES))
    assert [(w["title"], w["legacy"]) for w in got] == [
        ("456 intervention-aware features", False), ("1,023 features, experimental ones included", False),
        ("Legacy catalogue: 224 grouped concepts", True), ("Legacy catalogue: 668 grouped concepts", True)]
    assert "567 with less reliable names" in got[1]["note"]


@needs_node
def test_a_setting_the_base_does_not_hold_is_stored_only_when_changed():
    """The earlier two-interface study has no key for the rows, the sliders, the catalogue or the window: loaded and
    untouched it is its file; one changed field adds that key and no other."""
    got = _run_form_js("""
        const untouched = customStudyConfig(TWO, defaultForm(TWO), {});
        const rows = customStudyConfig(TWO, Object.assign(defaultForm(TWO), { grid_rows: 4, num_recommendations: 40 }), {});
        const pool = customStudyConfig(TWO, Object.assign(defaultForm(TWO), { slider_pool: 'not_mixed' }), {});
        const goal = customStudyConfig(BASE, Object.assign(defaultForm(BASE), { goal: 'block' }), {});
        const once = customStudyConfig(BASE, Object.assign(defaultForm(BASE), { goal: 'study' }), {});
        console.log(JSON.stringify({ untouched, rows, pool, goal, once, summary: configSummary(rows),
            words: [advancedWords(untouched), advancedWords(goal), advancedWords(once)] }))""")
    assert got["untouched"] == TWO_WAY
    for key in ("grid_rows", "num_sliders", "slider_pool", "min_resolution_width", "recall_steering_line"):
        assert key not in TWO_WAY and key not in got["untouched"], key
    assert got["rows"] == dict(TWO_WAY, grid_rows=4, num_recommendations=40)
    assert got["summary"][1:3] == [["Movies per list", "40"], ["Recommendation rows", "4"]]
    assert got["pool"] == dict(TWO_WAY, slider_pool="not_mixed")
    assert (got["goal"]["require_goal"], got["goal"]["goal_scope"]) == (True, "block")
    assert (got["once"]["require_goal"], got["once"]["goal_scope"]) == (True, "study")
    changed = {k for k in set(got["goal"]) | set(THREE_WAY) if got["goal"].get(k) != THREE_WAY.get(k)}
    assert changed <= {"require_goal", "goal_scope"}
    assert got["words"] == ["Centroid step, text bridge, goal before each approach",
                            "SAE feature step, text bridge, goal before each approach",
                            "SAE feature step, text bridge, goal asked once"]


@needs_node
def test_the_summary_follows_a_custom_study():
    got = _run_form_js("""
        const f = resizeForm(defaultForm(BASE), 2, modelTemplates(BASE), {3: BASE, 2: TWO});
        f.num_iterations = 5; f.num_sliders = 8; f.randomize = false;
        const config = customStudyConfig(BASE, f, { participants_needed: '12' });
        const text = clone(config); text.models = text.models.filter(m => m.steering_mode === 'text');
        console.log(JSON.stringify({ rows: configSummary(config), note: summaryNote(config, %s),
            same: sameStudy(config, BASE), one: configSummary(text), line: summaryLine(2, config.time_estimate) }))"""
                       % json.dumps(INFO))
    assert got["rows"] == [["Steering rounds", "5"], ["Movies per list", "20"], ["Recommendation rows", "2"],
                           ["Visible sliders", "8"], ["Approach order", "As listed"], ["Participants", "12"]]
    assert got["note"].startswith("Sliders, Text; 13 statements after each approach, a comparison of the two approaches")
    assert got["same"] is False
    # a study without sliders shows no slider count; one approach has no order
    assert got["one"][3] == ["Visible sliders", "None"] and got["one"][4] == ["Approach order", "One approach"]
    assert got["line"].startswith("Two approaches")


@needs_node
def test_a_list_must_fill_its_rows():
    got = _run_form_js("console.log(JSON.stringify([[20, 2], [21, 2], [20, 3], [21, 3], [20, 4], [20, 5], [1, 2]]"
                       ".map(([count, rows]) => listSizeMessage(count, rows))))")
    assert got[0] == "" and got[3] == "" and got[4] == ""
    assert got[1] == "Movies per list must be an even number, such as 20."
    assert got[2] == "Movies per list must be a multiple of 3, such as 30."
    assert got[5] == "Recommendation rows must be a whole number from 1 to 4."
    assert got[6] != ""


def test_the_route_gives_the_form_the_presets_the_sizes_and_nothing_historical():
    source = (ROOT / "server/plugins/steering/routes/admin.py").read_text(encoding="utf-8")
    create = source[source.index("def create("):]
    create = create[:create.index("\ndef ", 10)]
    for key in ('params["presets"]', 'params["slider_pool_sizes"]', 'params["questionnaire_info"]'):
        assert key in create, key
    assert "experimental_pool_label" not in source
    pytest.importorskip("jinja2")
    from server.plugins.steering.study_presets import load_study_presets

    ids = [p["id"] for p in load_study_presets()]
    assert "three-way-study" in ids and "interface-study" in ids  # the fixed design, and the legacy starting point


def test_the_interface_comparison_starts_with_the_planned_sixty_participants():
    """Author's sketch of 2026-12-13: the summary of the default design says Participants 60 (the planned sample of
    the thesis study). It is the first value of a recruitment field: the researcher can change or empty it, the
    stored file is otherwise the shipped one, and the number only sets the target on the results page."""
    from server.plugins.steering.study_presets import load_study_presets

    presets = {p["id"]: p for p in load_study_presets()}
    assert presets["three-way-study"]["participants_needed"] == 60
    assert "participants_needed" not in presets["three-way-study"]["config"]
    assert "participants_needed" not in presets["interface-study"]
    page = (ROOT / "server" / "plugins" / "steering" / "templates" / "sae_steering_create.html").read_text()
    field = page[page.index('id="participants-needed"'):].split(">", 1)[0]
    assert "thesis.participants_needed" in field
    # the earlier two-interface design does not inherit the number; a typed number is kept
    load = page[page.index("function loadDesign(config)"):].split("\n        }\n", 1)[0]
    assert "needed.dataset.edited !== '1'" in load
    assert "base === BASE && PRESET && PRESET.participants_needed ? String(PRESET.participants_needed) : ''" in load
    assert "event.target.dataset.edited = '1'" in page
