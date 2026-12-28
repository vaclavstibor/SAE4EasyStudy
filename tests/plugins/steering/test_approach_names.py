"""The approaches shown under their names (study option ``approach_naming``; supervisor and author, 2026-12-28).

With letters a participant met e.g. "Approach C", then "Approach A", then "Approach B" and had to remember which letter
was which on the final page. With ``approach_naming: "names"`` every page shows the configured name of the approach
("Slider Approach", "Textual Approach", "Example Approach"), the name the dashboard and the data already use. What stays:
the counterbalanced order of the blocks, the participant's random letters as the keys of the final answers, and the
order of the answer options, which follows those letters and so stays independent of the block order.
"""

import itertools
import json
from pathlib import Path

import pytest
from flask import session

from server.platform.persistence.base_models import Participation
from server.platform.persistence.db import db
from server.plugins.steering.service import participation as part
from server.plugins.steering.service import ranking
from server.plugins.steering.study_config import (
    APPROACH_NAMINGS,
    approach_naming_of,
    config_errors,
    normalize_study_config,
)
from tests._minimal_app import add_participation, make_app

ROOT = Path(__file__).resolve().parents[3]
PRESET = json.loads((ROOT / "qa/configs/study_s_t_c_feature.json").read_text(encoding="utf-8"))
NAMES = ["Slider Approach", "Textual Approach", "Example Approach"]  # in the order of the configuration: s, t, c
CONF = {
    "enable_comparison": True,
    "comparison_mode": "sequential",
    "randomize_approach_order": True,
    "approach_naming": "names",
    "models": [
        {"id": "s", "name": NAMES[0], "steering_mode": "sliders", "enabled_modalities": ["sliders"]},
        {"id": "t", "name": NAMES[1], "steering_mode": "text", "enabled_modalities": ["text"]},
        {"id": "c", "name": NAMES[2], "steering_mode": "examples", "enabled_modalities": ["examples"]},
    ],
}
LETTERS = dict(CONF, approach_naming="letters")


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path)
    with app.app_context():
        yield app
        db.session.remove()


def _participant(i):
    pid = add_participation("names%d" % i)
    order, labels = part.assign_counterbalanced(db.session.get(Participation, pid), 3)
    return pid, order, labels


def _enter(pid, order, labels):
    session.update(participation_id=pid, approach_order=order, approach_order_logged=True, approach_labels=labels)


# ---- the option ---------------------------------------------------------------------------------------------------------

def test_the_option_is_letters_unless_names_is_asked_for():
    assert APPROACH_NAMINGS == ("letters", "names")
    assert approach_naming_of({}) == approach_naming_of(None) == approach_naming_of({"approach_naming": "x"}) == "letters"
    assert approach_naming_of({"approach_naming": " Names "}) == "names"
    assert normalize_study_config({"models": []})["approach_naming"] == "letters"
    assert normalize_study_config(dict(CONF))["approach_naming"] == "names"
    # a mistyped value is refused when the study is created (it would silently show letters)
    assert any("approach_naming" in problem for problem in config_errors(dict(CONF, approach_naming="function")))
    assert not any("approach_naming" in problem for problem in config_errors(dict(CONF)))


def test_the_study_preset_shows_the_three_names_and_says_so_in_its_introduction():
    assert PRESET["approach_naming"] == "names"
    assert [(m["id"], m["name"]) for m in PRESET["models"]] == list(zip("stc", NAMES))
    intro = PRESET["text_overrides"]["study_intro"]
    assert "The approaches are called the Slider Approach, the Textual Approach and the Example Approach.</p>" in intro
    assert "Approach A" not in intro and "Approach B" not in intro and "Approach C" not in intro
    assert config_errors(PRESET) == []


# ---- what the participant reads ------------------------------------------------------------------------------------------

def test_every_block_is_shown_under_the_name_of_the_approach_it_runs(app):
    seen_orders = set()
    for i in range(12):
        pid, order, labels = _participant(i)
        seen_orders.add(tuple(order))
        with app.test_request_context("/"):
            _enter(pid, order, labels)
            shown = [part.phase_display_name(CONF, phase, fallback="x") for phase in range(3)]
            assert shown == [NAMES[order[phase]] for phase in range(3)]
            # inside a sentence the name takes the article: "Questionnaire for the Slider Approach"
            assert [part.phase_name_in_sentence(CONF, phase) for phase in range(3)] == ["the " + n for n in shown]
            # the letters are still the participant's own, block by block (the keys of the final answers)
            assert [part.phase_letter(CONF, phase) for phase in range(3)] == [labels[order[phase]] for phase in range(3)]
            # the same participant in a study with letters: nothing of the earlier behaviour changed
            lettered = [part.phase_display_name(LETTERS, phase, fallback="x") for phase in range(3)]
            assert lettered == ["Approach " + labels[order[phase]] for phase in range(3)]
            assert [part.phase_name_in_sentence(LETTERS, phase) for phase in range(3)] == lettered
    assert seen_orders == {tuple(p) for p in itertools.permutations(range(3))}  # 12 participants: every order twice


def test_a_name_missing_in_the_configuration_falls_back(app):
    pid, order, labels = _participant(0)
    conf = dict(CONF, models=[dict(m, name="") for m in CONF["models"]])
    with app.test_request_context("/"):
        _enter(pid, order, labels)
        # a nameless approach cannot be created (config_errors below); should one be stored, its block shows the
        # participant's own letter, as in a study with letters, never the label of its place in the configuration
        shown = [part.phase_display_name(conf, phase, fallback="x") for phase in range(3)]
        assert shown == ["Approach " + labels[order[phase]] for phase in range(3)]
        assert part.phase_display_name(CONF, 7, fallback="x") == "x"  # no such block
        # a name that brings its own article is not given a second one
        own = dict(CONF, models=[dict(m, name="The " + m["name"]) for m in CONF["models"]])
        assert not any(part.phase_name_in_sentence(own, phase).lower().startswith("the the") for phase in range(3))


def test_a_study_with_names_needs_a_name_for_every_approach_no_two_the_same_and_a_final_page_that_prints_them():
    from server.plugins.steering.study_config import TWO_WAY_FINAL_QUESTIONNAIRE, approach_names_error

    assert approach_names_error(CONF) is None and approach_names_error(PRESET) is None
    nameless = dict(CONF, models=[dict(CONF["models"][0], name=" ")] + CONF["models"][1:])
    assert "every approach needs a name" in approach_names_error(nameless)
    twice = dict(CONF, models=[CONF["models"][0], dict(CONF["models"][1], name="slider approach"), CONF["models"][2]])
    assert "same name" in approach_names_error(twice)
    two_way = dict(CONF, models=CONF["models"][:2], questionnaire_file=TWO_WAY_FINAL_QUESTIONNAIRE)
    assert "Approach A and B" in approach_names_error(two_way) and approach_names_error(two_way) in config_errors(two_way)
    # none of this concerns a study with letters, whatever its names are
    for conf in (nameless, twice, two_way):
        assert approach_names_error(dict(conf, approach_naming="letters")) is None
    # the two-way final page is the one that prints the letters itself
    page = (ROOT / "server/static/questionnairs" / TWO_WAY_FINAL_QUESTIONNAIRE).read_text(encoding="utf-8")
    assert "Approach A" in page and "Approach B" in page and "%%RANKING_HTML%%" not in page


# ---- the final comparison -------------------------------------------------------------------------------------------------

def test_shown_name_is_the_name_or_the_letter_label():
    assert ranking.shown_name("B") == ranking.shown_name("B", {}) == ranking.shown_name("B", {"A": "x"}) == "Approach B"
    assert ranking.shown_name("B", {"B": " Slider Approach "}) == "Slider Approach"


@pytest.mark.parametrize("fmt", ["best_worst", "ranking"])
def test_the_final_comparison_shows_names_and_keeps_the_letters_as_keys_and_order(fmt):
    names = {"B": "Slider Approach", "C": "Textual <Approach>", "A": "Example Approach"}
    plain = ranking.render_comparison_html(["C", "A", "B"], fmt)
    named = ranking.render_comparison_html(["C", "A", "B"], fmt, names=names)
    assert "Approach A" in plain and "Approach B" in plain and "Approach C" in plain
    assert "Approach A" not in named and "Approach B" not in named and "Approach C" not in named
    assert "Textual &lt;Approach&gt;" in named and "<Approach>" not in named  # a name is escaped
    # the options stand in the order of the letters (the participant's random mapping), whatever they are called
    first = named[: named.index("Textual &lt;Approach&gt;")]
    assert "Example Approach" in first and "Slider Approach" in first
    assert first.index("Example Approach") < first.index("Slider Approach")
    # only text differs: with the names put back to the letter labels the two pages are the same
    back = named
    for letter, name in names.items():
        back = back.replace(name.replace("<", "&lt;").replace(">", "&gt;"), "Approach %s" % letter)
    assert back == plain


def test_the_final_page_of_a_named_study_maps_each_letter_to_the_name_of_its_approach(app):
    from server.plugins.steering.routes import study

    conf = normalize_study_config(dict(PRESET))
    for i in range(6):
        pid, order, labels = _participant(i)
        with app.test_request_context("/"):
            _enter(pid, order, labels)
            letters = study._block_letters(conf)
            assert letters == [labels[order[phase]] for phase in range(3)]
            names = study._block_names(conf)
            # the letter of an approach names that approach: label i belongs to configured approach i
            assert names == {labels[i]: NAMES[i] for i in range(3)}
            study._set_final_questionnaire_context(conf)
            html = session["questionnaire_context"]["RANKING_HTML"]
            recall_html = session["questionnaire_context"]["RECALL_HTML"]
            for name in NAMES:
                assert name in html and name in recall_html
            for letter in "ABC":
                assert "Approach " + letter not in html and "Approach " + letter not in recall_html
            # the options: value = letter, in the order A, B, C; text = the name of that letter's approach
            best = html[html.index('name="'): html.index("</fieldset>")]
            assert [best.index('value="%s"' % letter) for letter in "ABC"] == sorted(best.index('value="%s"' % l) for l in "ABC")
            for letter in "ABC":
                assert 'value="%s" required><span>%s</span>' % (letter, names[letter]) in html \
                    or 'value="%s"><span>%s</span>' % (letter, names[letter]) in html
            # every recalled block carries its letter (a walk script follows a named study by it)
            assert [recall_html.index('data-label="%s"' % letter) for letter in letters] == sorted(
                recall_html.index('data-label="%s"' % letter) for letter in letters)
            # the recall aid lists the blocks in the order the participant met them
            met = [NAMES[order[phase]] for phase in range(3)]
            assert [recall_html.index(name) for name in met] == sorted(recall_html.index(name) for name in met)
            # a study with letters builds no name table
            assert study._block_names(normalize_study_config(dict(PRESET, approach_naming="letters"))) is None


def test_the_block_questionnaire_and_the_way_on_name_the_approach_with_its_article(app):
    from server.plugins.steering.routes import study

    conf = normalize_study_config(dict(PRESET))
    pid, order, labels = _participant(0)
    with app.test_request_context("/"):
        _enter(pid, order, labels)
        study._set_approach_questionnaire_context(conf, 1)
        assert session["questionnaire_context"]["APPROACH"] == "the " + NAMES[order[1]]
        study._set_approach_questionnaire_context(normalize_study_config(dict(PRESET, approach_naming="letters")), 1)
        assert session["questionnaire_context"]["APPROACH"] == "Approach " + labels[order[1]]
    # the two sentences of the questionnaire file read as sentences with either form
    page = (ROOT / "server/static/questionnairs/sae_interface_study_block_questionnaire.html").read_text(encoding="utf-8")
    assert "Questionnaire for %%APPROACH%%" in page and "your experience with <strong>%%APPROACH%%</strong>." in page
    template = (ROOT / "server/plugins/steering/templates/steering_interface.html").read_text(encoding="utf-8")
    assert "'Continue to ' ~ next_phase_name" in template
    # the title shows the name; the letter rides along as an attribute, never as text
    assert '<b id="study-title"{% if approach_letter %} data-label="{{ approach_letter }}"{% endif %}>' in template
    controller = (ROOT / "server/plugins/steering/service/session_controller.py").read_text(encoding="utf-8")
    assert '"approach_letter": (phase_letter(conf, current_phase) or "") if is_sequential else ""' in controller


# ---- the data ------------------------------------------------------------------------------------------------------------

def test_the_export_says_which_naming_ran_and_the_order_event_carries_the_names():
    from server.platform.eventlog import export
    from server.plugins.steering.service import export_spec  # noqa: F401  (registers the settings)

    assert "approach_naming" in export.registered_manifest_settings()
    source = (ROOT / "server/plugins/steering/service/participation.py").read_text(encoding="utf-8")
    event = source[source.index('"approach-order-assigned"'):]
    event = event[: event.index("allow_no_approach=True")]
    # order (indices), the names by configured approach and in the order met, and the participant's letters
    for key in ('"approach_order"', '"model_names"', '"effective_order"', '"approach_labels"'):
        assert key in event
