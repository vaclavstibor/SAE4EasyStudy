"""The console page (2026-12-02): the steering page as one window with three zones (the author picked the "console"
mock-up). Torch-free: the pure functions are cut out of the template and run in node; the rest checks the rendered markup and
the stylesheet.  Package B1a: skeleton, tokens for both skins, the layout solver, the card, the coach, the main button."""

import json
import re
from pathlib import Path

import pytest

from tests.plugins.steering.test_interface_js_logic import SRC, _function_source, _node, needs_node
from tests.plugins.steering.test_study_features import _markup, _render

ROOT = Path(__file__).resolve().parents[3]
CSS = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
SECTION11 = CSS[CSS.index("/* ---- 11 steering page"): CSS.index("/* ---- 12 questionnaires")]


# ---- the layout solver ---------------------------------------------------------------------------------------------

# ---- the card ------------------------------------------------------------------------------------------------------

@needs_node
def test_the_card_title_parts_add_up_to_the_title_byte_for_byte():
    """The log's label of a card is its text: splitting the title into spans for the stylesheet must not change it."""
    titles = ["The Matrix (1999)", "Star Trek: First Contact (1996)", "No Year At All", "Seven (a.k.a. Se7en) (1995)", "X" * 120 + " (2000)",
              "Double  Space:  Colon (2005)", "Title (1999) extra", "A: b (1999)", "", "(2001)", "Tom & Jerry: The Movie (1992)", "Title\\t(1999)"]
    got = _node("const escapeText = v => String(v).replace(/[&<>\"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;', \"'\": '&#39;'}[c]));"
                + _function_source("splitCardTitle")
                + "const titles = %s; console.log(JSON.stringify(titles.map(t => { const p = splitCardTitle(t);"
                  " return [p.name + p.rest + p.gap + (p.year ? '(' + p.year + ')' : '') === t, p.rest !== '', p.year]; })));" % json.dumps(titles))
    assert [ok for ok, _, _ in got] == [True] * len(titles)
    cut = {t: c for t, (_, c, _) in zip(titles, got)}
    assert cut["Star Trek: First Contact (1996)"] is True   # long, colon after 8 characters: the short title shows
    assert cut["The Matrix (1999)"] is False and cut["A: b (1999)"] is False
    assert [y for _, _, y in got][:2] == ["1999", "1996"]


def test_the_card_rules_of_the_steering_page_are_not_in_the_shared_card_section():
    """Section 8 is shared with the elicitation page: the .rec-* halves are removed, the movie-card halves stay."""
    section8 = CSS[CSS.index("/* ---- 8 the movie card"): CSS.index("/* ---- 9 elicitation")]
    assert ".rec-" not in section8 and ".movie-poster-frame {" in section8 and ".selected-badge {" in section8



# ---- the coach (the steps of the round) ---------------------------------------------------------------------------------

COACH = """
    const base = {starting: false, selecting: false, final: false, complete: false, finishAsk: false, pending: 0, round: 2, maxRound: 3,
                  selected: 2, steer: 'THE-SENTENCE', criterion: 'CRIT', copy: 'COPY', questionnaire: true};
    const state = o => Object.assign({}, base, o);
    const brief = s => coachSteps(s).map(x => x.state[0] + ':' + x.label + (x.guide ? '|' + x.guide : '') + (x.sub ? '|' + x.sub : '') + (x.small ? '|' + x.small : ''));
"""


# ---- the skin ------------------------------------------------------------------------------------------------------

# ---- the wording that changed, pinned (BUILD_PLAN A0.15) ---------------------------------------------------------------

def test_the_buttons_keep_their_words_and_the_names_the_server_reads():
    page = _markup(_render("sliders", ["sliders", "reset"]))
    for word in (">Update recommendations</button>", ">Continue</button>", ">Undo last change</button>", ">Reset all controls</button>"):
        assert word in page, word
    assert "Get Recommendations" not in page and "I'm done with the selection" not in page
    # the finish question is the study's option and off by default: its words are tested in test_console_b3
    assert "Finish with this list" not in page and "Yes, finish" not in page
    for name in ("sliders", "Sliders"):
        assert "Approach A" in page and ">%s<" % name not in page   # no condition's name next to the block label


def test_the_look_is_normalised_into_the_config_snapshot_of_the_export():
    from server.plugins.steering.study_config import normalize_study_config

    assert normalize_study_config({})["steering_theme"] == "light"
    assert normalize_study_config({"steering_theme": "dark"})["steering_theme"] == "dark"
    assert normalize_study_config({"steering_theme": "neon"})["steering_theme"] == "light"
    assert normalize_study_config({"steering_theme": None})["steering_theme"] == "light"


# ---- package B1b: the locked view, the finished part, the finish question, loading and toasts ------------------------------

IN_FORCE = """const escapeText = v => String(v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
    const IN_FORCE_MAX = 4; const IN_FORCE_RELOAD = 'Your earlier steering is already in this list.';"""


def test_the_finish_question_keeps_its_text_and_drops_what_it_says_it_drops():
    """The question says: changes you have not sent are dropped. The three conditions' waiting changes are dropped in the
    page (marks, the text box, slider values back to what was sent) and the server discards the draft request."""
    body = _function_source("finishBlockEarly")
    assert "delete exampleMarks[movieId]" in body                                   # C: marks
    assert "box.value = ''" in body                                                  # T: the box
    assert "featureAdjustments[fid] = sentAdjustments[fid] || 0" in body             # S: slider values back to what was sent
    actions = (ROOT / "server/plugins/steering/routes/steering/actions.py").read_text(encoding="utf-8")
    assert 'text_requests.save(draft_state={"text": "", "clauses": []})' in actions   # T: the draft request of the round
    show = _function_source("showFinishConfirm") + _function_source("hideFinishConfirm")
    assert "getElementById('finish-no-btn')?.focus()" in show and "moveFocus('#finish-early-btn')" in show
    assert "event.key === 'Escape') hideFinishConfirm()" in SRC


@needs_node
def test_an_error_toast_is_not_one_of_the_two_that_the_stylesheet_may_hide():
    got = _node("""const el = {}; const container = {appendChild() {}};
        const document = {getElementById: () => container, createElement: () => el};
        const setTimeout = () => 0;""" + _function_source("showToast") + """
        const out = {};
        for (const m of ['Error: x', 'Error getting recommendations: y', 'Could not finish this part. Please try again.', 'Could not record the mark. Please try again.',
                         'Your last change was undone.', 'Concept set back to 0.']) { showToast(m); out[m] = el.className; }
        console.log(JSON.stringify(out));""")
    assert [c for c in got.values()].count("toast-msg sk-toast-error") == 4 and got["Your last change was undone."] == "toast-msg"
    assert ".toast-container .toast-msg:nth-last-child(n+3):not(.sk-toast-error) { display: none; }" in SECTION11
    assert "@keyframes steer-toast-in" in SECTION11 and "@keyframes steer-toast-out" in SECTION11


# ---- the pages of T and C (the controls themselves are tested in test_study_controls.py) ------------------------------------

def _t_page(**extra):
    return _markup(_render("text", ["text", "reset"], text_bridge_mode=True, text_examples=False, block_goal="G", **extra))


def _c_page(**extra):
    return _markup(_render("examples", ["examples", "reset"], block_goal="G", **extra))


def test_the_tick_and_the_marks_are_a_check_a_plus_and_a_minus():
    """The select step shows a green ring and a check on a selected card; the steer step shows the + and - buttons (C) and no check."""
    assert "#steer-app[data-step=\"steer\"] .rec-card .selected-badge { display: none; }" in SECTION11
    assert "linear-gradient(currentColor, currentColor) center / 1.7px 10px no-repeat" in SECTION11        # the plus has a stroke up and down
    assert ".mark-btn.mark-less::before { background: linear-gradient(currentColor, currentColor) center / 10px 1.7px no-repeat; }" in SECTION11
    bar = _function_source("markBarHtml")
    assert "'More like this'" in bar and "'Less like this'" in bar and 'class="mark-btn ${cls}' in bar     # words and classes as before


def test_no_condition_name_reaches_a_participant_page_next_to_the_block_label():
    pages = {"S": _markup(_render("sliders", ["sliders", "reset"], block_goal="G")), "T": _t_page(), "C": _c_page()}
    for cond, page in pages.items():
        head = page[page.index("<header"):page.index("</header>")]
        assert "Approach A" in head, cond
        text = re.sub(r"<[^>]+>", " ", head)
        for name in ("Sliders", "Text", "Clicks", "Marks", "Examples", "Sliders:", "Marks:"):
            assert name not in text, (cond, name)

