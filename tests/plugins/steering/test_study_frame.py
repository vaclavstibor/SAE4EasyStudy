"""The frame of the steering page (2026-12-11, the supervisor's feedback): one instruction per step, a select step on every
list, two complete rows, the control dimmed by opacity and `inert`. Since 2026-12-14 (his second feedback: the button at the
bottom right was overlooked, the instruction was far from where it is used) the two steps are two numbered lines, each with
its instruction, a short status and its button; the bar at the bottom is gone. Torch-free: the template is
rendered with jinja, the pure functions are cut out of it and run in node, the stylesheet is read as text.
The inside of the three controls (S, T, C) is pinned in test_console_page.py and the tests of each control."""

import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

import pytest

from tests.plugins.steering.test_interface_js_logic import SRC, _function_source, _node
from tests.plugins.steering.test_study_features import _markup, _render

ROOT = Path(__file__).resolve().parents[3]
CSS = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
SECTION11 = CSS[CSS.index("/* ---- 11 steering page"): CSS.index("/* ---- 12 questionnaires")]
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

KINDS = {
    "S": ("sliders", ["sliders", "reset"], {}),
    "T": ("text", ["text", "reset"], {"text_bridge_mode": True}),
    "C": ("examples", ["examples", "reset"], {}),
}
STEPS = {
    "select": {},
    "steer": {"preferences_approved": True},
    "final": {"iteration": 4, "iteration_locked_final": True},
}


def _page(kind, step="select", raw=False, **extra):
    mode, mods, own = KINDS[kind]
    html = _render(mode, mods, block_goal="A light comedy", **own, **STEPS[step], **extra)
    return html if raw else _markup(html)


# ---- the order of the regions and the one instruction -----------------------------------------------------------------

# line 1 (select, Continue) is above the list; line 2 (steer, Update recommendations) is above what it is about: the control
# in S and T, the list in C, whose marks are on the cards
LIST, LINE2 = 'id="recommendations-section"', 'id="step-steer"'
REGIONS = {kind: ['id="steer-head"', 'id="goal-reminder"', 'id="step-select"', 'id="instruction"',
                  *([LINE2, LIST] if kind == "C" else [LIST, LINE2]), 'id="steering-panel"', 'id="prev-adjustments"']
           for kind in "STC"}


@pytest.mark.parametrize("kind", ["S", "T", "C"])
@pytest.mark.parametrize("step", ["select", "steer", "final"])
def test_the_regions_come_in_the_order_of_the_page_and_of_the_tab_key(kind, step):
    page = _page(kind, step)
    at = [page.index(r) for r in REGIONS[kind]]
    assert at == sorted(at), (kind, step)
    assert 'id="steer-foot"' not in page and "sticky-foot" not in page       # no bar at the bottom of this page
    # the control sits after the list; each button stands in its step's line, after the sentence and the status
    assert page.index('id="steering-lock-target"') > page.index('id="recs-single"')
    line1 = page[page.index('id="step-select"'):page.index("</div>", page.index('id="step-select"'))]
    line2 = page[page.index(LINE2):page.index('id="steering-panel"' if kind != "C" else LIST)]
    assert line1.index('id="instruction"') < line1.index('id="select-status"') < line1.index('id="approve-preferences-btn"')
    assert line2.index('id="steer-instruction"') < line2.index('id="foot-status"') < line2.index('id="apply-btn"')
    assert 'id="final-continue"' in line1 and line1.count('class="step-num"') == line2.count('class="step-num"') == 1


@pytest.mark.parametrize("kind,sentence", [("S", "Move a slider to say what you want more or less of, then update."),
                                           ("T", "Describe what you want more or less of, then update."),
                                           ("C", "Press More like this or Less like this on movies, then update.")])
def test_one_instruction_sentence_per_step_and_no_other_in_the_control(kind, sentence):
    page = _page(kind)
    assert page.count('id="instruction"') == 1 and page.count('id="steer-instruction"') == 1 and page.count("<h2") == 2
    line2 = re.search(r'<h2 class="steer-instruction" id="steer-instruction">(.*?)</h2>', page, re.S).group(1)
    assert page.count("Select the movies you would like to watch.") == 1 and re.sub(r"<[^>]+>", "", line2) == sentence
    # C names its two buttons by showing them (the author, 2026-12-17): drawn as on a card, greyer, not to be pressed
    samples = re.findall(r'<span class="mark-sample (mark-more|mark-less)">([^<]+)</span>', line2)
    assert samples == ([("mark-more", "More like this"), ("mark-less", "Less like this")] if kind == "C" else [])
    assert "<button" not in line2
    assert 'data-n="1"' in page and 'data-n="2"' in page       # the numbers of the two steps
    for old in ("steering-instructions", "list-basis", "coach", "approval-card", "step2-label", "lock-hint", "in-force",
                "no-change-note", "final-note", "steering-lock-message", "control-state", "micro-line"):
        assert old not in page, old


def test_every_step_has_its_sentence_and_the_page_table_has_no_other():
    assert "const INSTRUCTIONS = {{ instructions | tojson }};" in SRC     # the table is the server-rendered one below, nothing else
    for sentence in ("Select the movies you would like to watch.",
                     "Move a slider to say what you want more or less of, then update.",
                     "Describe what you want more or less of, then update.",
                     "Press More like this or Less like this on movies, then update.",
                     "Your earlier selection on this list is filled in. Change it if you like, then continue.",
                     "Press the button to get your next list.",
                     "This is your final list. Select the movies you would like to watch, then continue.",
                     "This is your final list. Look through it, then continue."):
        assert sentence in SRC, sentence
    assert SRC.count("Move a slider to say") == 1


# ---- data-step -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["S", "T", "C"])
def test_data_step_follows_the_state_and_only_the_steer_step_has_a_live_control(kind):
    select, steer, final = (_page(kind, s) for s in ("select", "steer", "final"))
    for page, step in ((select, "select"), (steer, "steer"), (final, "final")):
        assert 'id="steer-app"' in page and 'data-step="%s"' % step in page and 'data-kind="%s"' % kind in page
    panel = lambda page: re.search(r'<section[^>]*id="steering-panel"[^>]*>', page).group(0)
    assert " inert" in panel(select) and " inert" not in panel(steer)
    assert " hidden" in panel(final)
    # the control is dimmed by opacity and inert, never by an overlay
    assert '#steer-app[data-step="select"] .steering-panel' in SECTION11 and "opacity: 0.45" in SECTION11
    assert "overlay" not in re.sub(r"/\*.*?\*/", "", SECTION11, flags=re.S).lower()


def test_the_server_step_wins_and_the_page_works_it_out_when_the_server_sends_none():
    assert 'data-step="steer"' in _page("S", "select", step_state="steer")
    assert 'data-step="select"' in _page("S", "steer", step_state="select")
    assert 'data-step="steer"' in _page("S", "select", selection_scope="legacy")        # legacy: the starting list has no select step
    assert 'data-step="select"' in _page("S", "select", selection_scope="every_list")


def test_the_select_step_exists_on_the_starting_list_and_the_selection_comes_back_after_a_reload():
    raw = _page("S", "select", raw=True, selection_state={"ids": [11, 13], "list_number": 1, "confirmed": False})
    assert "RESTORED_SELECTION" in raw and "[11, 13]" in raw.replace(",", ", ").replace(",  ", ", ")


def test_dimming_by_opacity_in_the_steer_step_and_hover_brings_the_list_back():
    assert '#steer-app[data-step="steer"]:not([data-kind="C"]) .recs-panel { opacity: 0.6; }' in SECTION11
    assert "opacity: 0.9" in SECTION11 and ".recs-panel:focus-within" in SECTION11 and ".recs-panel:hover" in SECTION11


def test_the_select_marks_are_gone_in_the_steer_step_and_the_mark_buttons_appear_only_there():
    assert '#steer-app[data-step="steer"] .rec-card .selected-badge { display: none; }' in SECTION11
    assert ".rec-mark-bar { display: none;" in SECTION11 and '#steer-app[data-step="steer"] .rec-mark-bar { display: grid; }' in SECTION11
    apply_step = _function_source("applyStep")
    assert "'.mark-btn'" in apply_step and "disabled = !steer" in apply_step


# ---- one main button ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["S", "T", "C"])
@pytest.mark.parametrize("step", ["select", "steer", "final"])
def test_exactly_one_main_button_can_be_pressed_and_it_stands_in_its_steps_line(kind, step):
    page = _page(kind, step)
    buttons = dict(re.findall(r'<(?:button|a)\b[^>]*id="(approve-preferences-btn|apply-btn|final-continue)"([^>]*)>', page))
    assert len(buttons) == 3
    line2 = re.search(r'<div class="step-line" id="step-steer"([^>]*)>', page).group(1)
    off = lambda rest: bool(re.search(r"\b(hidden|disabled)\b", rest))
    live = [b for b, rest in buttons.items() if not off(rest) and not (b == "apply-btn" and "hidden" in line2)]
    assert live == [{"select": "approve-preferences-btn", "steer": "apply-btn", "final": "approve-preferences-btn"}[step]], live
    # Update recommendations is on the page before the selection is confirmed, disabled: the order of the two steps is seen
    assert ("disabled" in buttons["apply-btn"]) == (step != "steer") and "hidden" not in buttons["apply-btn"]
    assert ("hidden" in line2) == (step == "final")           # the final list has line 1 only
    assert ("hidden" in buttons["approve-preferences-btn"]) == (step == "steer")


def test_the_step_lines_are_styled_by_the_step_and_the_open_one_stays_under_the_top_bar():
    lines = SECTION11[SECTION11.index("/* 11c"):SECTION11.index("/* 11d")]
    sticky = lines[lines.index('#steer-app[data-step="select"] #step-select, #steer-app[data-step="final"] #step-select'):]
    assert "position: sticky; top: 52px;" in sticky[:sticky.index("}")] and '#steer-app[data-step="steer"] #step-steer' in sticky[:sticky.index("{")]
    assert '#steer-app[data-step="select"] #step-steer .step-num { background: var(--tick); }' in lines       # not open yet: muted
    assert '#steer-app[data-step="steer"] #step-select .step-num { background: var(--ok); }' in lines         # done: a tick
    assert '#steer-app[data-select-step="no"] #step-select { display: none; }' in lines.replace(
        '#steer-app[data-step="final"] .step-num, #steer-app[data-select-step="no"] .step-num, ', "")
    assert "app.dataset.selectStep = hasSelectStep() ? 'yes' : 'no'" in _function_source("applyStep")
    assert ".sticky-foot" not in SECTION11 and "steer-foot" not in CSS and "steer-foot" not in SRC


def test_the_main_button_keeps_the_ids_and_words_of_the_click_log():
    page = _page("S", "steer")
    assert ">Update recommendations</button>" in page and ">Continue</button>" in page
    final = _page("S", "final")
    assert "Continue to the questionnaire</button>" in final


def test_the_finish_early_button_is_off_unless_the_study_allows_it():
    assert "finish-early-btn" not in _page("S", "steer")
    assert 'id="finish-early-btn"' in _page("S", "steer", allow_finish_early=True)


# ---- no layout solver, no skins -------------------------------------------------------------------------------------------

def test_there_is_no_layout_solver_and_no_skin_in_the_template_or_the_stylesheet():
    for gone in ("steerLayout", "data-skin", "skin-dark", "applySkin", "coachSteps", "renderCoach", "lockHint", "listBasisHtml",
                 "renderGenrePills", "showNoChangeNote", "renderInForce", "setSteeringLocked", "loading-overlay"):
        assert gone not in SRC, gone
    for gone in ("data-skin", "body.steer-page[data-skin", "--sk-ph:", "--sk-pw:", "--sk-con:", "sk-in-force", "lock-hint"):
        assert gone not in CSS, gone
    assert "#steer-app" in CSS
    # the control has no height of its own and no inner scroll (the page scrolls), and no second set of tokens
    assert "--ctl-h" not in SECTION11 and "--sk-" not in SECTION11 and "sk-solo" not in SECTION11 and "sk-solo" not in SRC


def test_the_page_uses_the_shared_tokens_and_no_second_colour_scheme():
    for token in ("--accent", "--ink", "--muted", "--line", "--surface", "--bg"):
        assert "var(%s" % token in SECTION11, token
    # a colour literal only where the shared stylesheet has none (forced-colors keywords are not colours)
    frame = re.sub(r"/\*.*?\*/", "", SECTION11[: SECTION11.index("/* 11d")], flags=re.S)       # the frame; 11d is the control's, restyled next
    assert set(re.findall(r"#[0-9a-fA-F]{3,8}\b", frame)) <= {"#fff", "#dfe3e8"}        # white text on a tint; the empty poster's grey


# ---- two complete rows, columns from the server ---------------------------------------------------------------------------

@pytest.mark.parametrize("count,cols", [(20, 10), (12, 6), (14, 7), (6, 3)])
def test_the_columns_are_half_the_number_of_movies_and_come_from_the_server(count, cols):
    page = _page("S", num_recommendations=count)
    assert "--cols:%d" % cols in page.replace(" ", "")
    assert page.replace(" ", "").count("--cols:") == 1


def test_a_value_from_the_server_wins_and_the_page_never_hard_codes_a_column_number():
    assert "--cols:8" in _page("S", num_recommendations=20, grid_columns=8).replace(" ", "")
    css_rule = SECTION11[SECTION11.index(".recommendations-scroll {"):][:400]
    assert "repeat(var(--cols, 10)" in css_rule                     # 10 is the fallback of a page without the variable, not a layout
    assert "@media (max-width: 899.98px)" in SECTION11 and "@media (max-width: 639.98px)" in SECTION11
    assert "repeat(5," in SECTION11 and "repeat(4," in SECTION11          # the small screens are media queries, not numbers from the page


def test_two_complete_rows_at_every_even_size():
    for n in range(2, 41, 2):
        assert n % (n // 2) == 0 and n // (n // 2) == 2


def test_the_cards_are_scaled_by_css_and_compact_at_1280():
    assert "aspect-ratio: 2 / 3" in CSS and "128px" in SECTION11
    assert "@media (max-width: 1360px)" in SECTION11        # compact at the 1280 px window of the study
    assert "steerLayout" not in SRC and "style.width" not in _function_source("renderRecommendations")


# ---- the history slot ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["S", "T", "C"])
def test_previous_adjustments_is_one_empty_collapsed_details_in_its_final_place(kind):
    page = _page(kind, "steer")
    m = re.search(r'<details[^>]*id="prev-adjustments"[^>]*>', page)
    assert m and " open" not in m.group(0) and 'data-kind="%s"' % kind in m.group(0)
    body = re.search(r'<div[^>]*id="prev-adjustments-body"[^>]*>(.*?)</div>', page, re.S)
    assert body and re.sub(r"<!--.*?-->", "", body.group(1), flags=re.S).strip() == ""
    assert "Previous adjustments" in page and 'id="undo-btn"' in page and 'id="reset-all-btn"' in page
    # after the control: the last region of the page
    assert page.index('id="steering-panel"') < page.index('id="prev-adjustments"')


def test_the_final_list_has_no_control_and_no_previous_adjustments():
    final = _page("S", "final")
    for tag in ('id="steering-panel"', 'id="prev-adjustments"'):
        assert re.search(r'<[^>]*%s[^>]*\bhidden\b' % tag, final), tag


# ---- the element budget ---------------------------------------------------------------------------------------------------------

VOID = {"br", "img", "input", "hr", "meta", "link", "source"}


class _Budget(HTMLParser):
    """Counts the elements of #steer-app that a participant sees, outside the control (#steering-panel) and the cards. Not counted:
    elements with `hidden`, svg parts, the children of a closed <details> (its summary counts), script and style."""

    def __init__(self):
        super().__init__()
        self.stack, self.counted, self.inside = [], [], False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.stack.append((tag, a))
        if tag in VOID:
            self._count(tag, a)
            self.stack.pop()
        else:
            self._count(tag, a)

    def handle_endtag(self, tag):
        while self.stack:
            if self.stack.pop()[0] == tag:
                break

    def _count(self, tag, a):
        chain = self.stack
        if not any(t == "div" and x.get("id") == "steer-app" for t, x in chain):
            return
        for i, (t, x) in enumerate(chain):
            if "hidden" in x or t in ("script", "style", "template", "svg"):
                return
            if x.get("id") == "steering-panel" or "rec-card" in (x.get("class") or "").split():
                return
            if t == "details" and "open" not in x and i < len(chain) - 1 and chain[i + 1][0] != "summary":
                if not (tag == "summary" and i == len(chain) - 2):
                    return
        self.counted.append((tag, a.get("id"), a.get("class")))


def _budget(kind, step, **extra):
    html = re.sub(r"<(script|style)\b.*?</\1>", "", _page(kind, step, raw=True, **extra), flags=re.S | re.I)
    p = _Budget()
    p.feed(html)
    return p.counted


# The frame decides the limit: the elements outside the control and the cards on any list (the head with its progress bar, the
# goal, the two step lines with a number, a sentence, a status and a button each, the list, the empty history slot). It was 22
# with one instruction and the bar at the bottom; the second line with its sentence and the two numbers brought it to 26.
FRAME_LIMIT = 26
# C shows its two buttons inside the sentence of line 2 (the author, 2026-12-17): two elements more while that line shows
C_SAMPLES = 2


def _frame_size(kind, step):
    counted = _budget(kind, step)
    samples = [c for c in counted if "mark-sample" in (c[2] or "")]
    assert len(samples) == (C_SAMPLES if kind == "C" and step != "final" else 0), (kind, step, samples)
    return len(counted) - len(samples)


@pytest.mark.parametrize("kind", ["S", "T", "C"])
@pytest.mark.parametrize("step", ["select", "steer", "final"])
def test_the_element_budget_outside_the_control_and_the_cards(kind, step):
    counted = _budget(kind, step)
    assert _frame_size(kind, step) <= FRAME_LIMIT, (kind, step, len(counted), counted)
    ids = [i for _, i, _ in counted if i]
    assert len(ids) == len(set(ids))
    # one main button per line on the page: both lines before the final list (one of the two buttons is disabled or hidden)
    main = [i for i in ids if i in ("approve-preferences-btn", "apply-btn", "final-continue")]
    assert main == {"select": ["approve-preferences-btn", "apply-btn"], "steer": ["apply-btn"], "final": ["approve-preferences-btn"]}[step], main


def test_the_budget_is_the_same_for_the_three_interfaces():
    for step in ("select", "steer", "final"):
        sizes = {k: _frame_size(k, step) for k in KINDS}   # C's two sample buttons aside
        assert len(set(sizes.values())) == 1, (step, sizes)


def test_the_budget_counts_what_it_should_and_a_new_element_would_fail_it():
    base = len(_budget("S", "select"))
    assert base >= 15
    html = _page("S", "select", raw=True).replace('<p class="steer-goal"', '<p class="x"></p><p class="steer-goal"', 1)
    p = _Budget()
    p.feed(re.sub(r"<(script|style)\b.*?</\1>", "", html, flags=re.S | re.I))
    assert len(p.counted) == base + 1


# ---- the selection and the server ---------------------------------------------------------------------------------------------------

def test_the_selection_is_never_sent_as_an_exclusion():
    payload = _function_source("buildAdjustmentPayload")
    assert "const allExcluded = [...(window.excludedMoviesFromText || [])];" in payload      # only what the text mechanism excludes
    assert "likedMovies" not in payload
    assert "liked_movies: Object.keys(likedMovies).map(Number)" in _function_source("fetchAndRender")       # the audit record keeps it


def test_the_confirmation_posts_the_selection_and_then_the_page_moves_on():
    body = _function_source("approvePreferences")
    assert "ROUTES.approvePreferences" in body and "liked_movies" in body
    assert "applyStep" in body and "FINAL_NEXT_URL" in body


# ---- the pure functions (node) -------------------------------------------------------------------------------------------------------

@needs_node
def test_step_and_instruction_are_pure_functions_of_the_state():
    script = "\n".join(_function_source(n) for n in ("stepOf", "instructionKey")) + """
        const base = {locked: false, finalPending: false, legacyStarting: false, approved: false};
        const s = o => stepOf(Object.assign({}, base, o));
        console.log(JSON.stringify({
            steps: [s({}), s({approved: true}), s({finalPending: true}), s({locked: true, approved: true}), s({legacyStarting: true})],
            keys: [instructionKey('select', 'S', false), instructionKey('steer', 'S', false), instructionKey('steer', 'T', false),
                   instructionKey('steer', 'C', false), instructionKey('steer', 'N', false), instructionKey('final', 'S', false),
                   instructionKey('final', 'S', true)]}));"""
    got = _node(script)
    assert got["steps"] == ["select", "steer", "final", "final", "steer"]
    assert got["keys"] == ["select", "steer_S", "steer_T", "steer_C", "steer_N", "final", "final_done"]


PREFILLED_SENTENCE = "Your earlier selection on this list is filled in. Change it if you like, then continue."


@pytest.mark.parametrize("kind", ["S", "T", "C"])
def test_a_starting_list_that_opens_filled_in_says_so_in_line_1(kind):
    """2026-12-17: from the second block on the starting list opens with the earlier selection ticked (the server fills it
    in). Line 1 says so, in the place of the select sentence, until the block's first list request."""
    filled = {"prefilled_selection": [5, 7], "selection_state": {"ids": [5, 7], "list_number": 1, "confirmed": False}}
    page = _page(kind, **filled)
    line1 = re.search(r'<h2 class="steer-instruction" id="instruction"[^>]*>(.*?)</h2>', page, re.S).group(1)
    assert line1 == PREFILLED_SENTENCE and "Select the movies you would like to watch." not in page
    raw = _page(kind, raw=True, **filled)
    assert "const PREFILLED = [5, 7];" in raw and "const RESTORED_SELECTION = [5, 7];" in raw   # the ticks are the server's
    # nothing filled in (the first block), a later list, the final list: the usual sentences
    assert PREFILLED_SENTENCE not in _page(kind) and "const PREFILLED = [];" in _page(kind, raw=True)
    assert PREFILLED_SENTENCE not in _page(kind, iteration=2, **filled)
    assert PREFILLED_SENTENCE not in _page(kind, "final", **filled)


@needs_node
def test_the_select_sentence_of_a_filled_in_list_is_a_pure_rule():
    got = _node(_function_source("selectSentenceKey") + """
        console.log(JSON.stringify([selectSentenceKey('select', 3, true), selectSentenceKey('select', 0, true),
                                    selectSentenceKey('select', 3, false), selectSentenceKey('final', 3, true),
                                    selectSentenceKey('steer_S', 3, true)]));""")
    assert got == ["select_prefilled", "select", "select", "final", "steer_S"]


@needs_node
def test_the_foot_status_and_the_round_text_say_only_what_is_true():
    script = "\n".join(_function_source(n) for n in ("selectedCountText", "footStatusText", "roundStatus")) + """
        console.log(JSON.stringify([footStatusText('select', 2, 0), footStatusText('final', 1, 0), footStatusText('steer', 2, 0),
                                    footStatusText('steer', 0, 1), footStatusText('steer', 0, 3),
                                    roundStatus('Part 1 of 2', 2, 3, false), roundStatus('Part 1 of 2', 4, 3, true), roundStatus('', 1, 3, false)]));"""
    got = _node(script)
    assert got[:5] == ["2 movies selected", "1 movie selected", "No changes yet", "1 change ready to apply", "3 changes ready to apply"]
    assert got[5] == {"text": "Part 1 of 2, round 2 of 3", "pct": 50}
    assert got[6] == {"text": "Part 1 of 2, final list", "pct": 100} and got[7]["text"] == "Round 1 of 3"


# ---- a round without change is asked about once (the author, 2026-12-29) -------------------------------------------------

NO_CHANGE_SENTENCES = {"sliders": "You have not moved any slider in this round.",
                       "text": "You have not written a request in this round.",
                       "examples": "You have not marked any movie in this round."}
GENERAL_SENTENCE = "You have not changed anything in this round."
MODE_KIND = {"sliders": "S", "text": "T", "examples": "C"}
_ASK_CONSTS = "const NO_CHANGE_READ_MS = 700;\n"


@needs_node
def test_update_without_a_change_is_held_once_and_says_what_is_missing():
    got = _node(_ASK_CONSTS + "\n".join(_function_source(n) for n in (
        "noChangeText", "holdsUpdateToAsk", "pressTooSoon", "mainButtonText")) + """
        console.log(JSON.stringify({
            text: ['sliders', 'text', 'examples', 'both', 'toggles'].map(m => noChangeText(m, false)),
            touched: ['sliders', 'text', 'examples'].map(m => noChangeText(m, true)),
            held: [holdsUpdateToAsk('S', 0, false), holdsUpdateToAsk('T', 0, false), holdsUpdateToAsk('C', 0, false)],
            passed: [holdsUpdateToAsk('S', 0, true), holdsUpdateToAsk('S', 1, false), holdsUpdateToAsk('T', 2, true),
                     holdsUpdateToAsk('N', 0, false)],
            soon: [pressTooSoon(true, 1000, 1100), pressTooSoon(true, 1000, 1699), pressTooSoon(true, 1000, 1700),
                   pressTooSoon(false, 1000, 1001)],
            button: [mainButtonText(false, false), mainButtonText(false, true), mainButtonText(true, true), mainButtonText(true, false)],
        }));""")
    assert got["text"][:3] == [NO_CHANGE_SENTENCES[m] for m in ("sliders", "text", "examples")]
    assert got["text"][3] == got["text"][4] == GENERAL_SENTENCE      # any other control: the general sentence
    # a change made and taken back, or a text request that found nothing: "you have not moved / written / marked" would
    # not be true, so the general sentence
    assert got["touched"] == [GENERAL_SENTENCE] * 3
    assert got["held"] == [True, True, True]                 # nothing waiting, not asked yet: the press is held
    # asked already, or something waits, or the page has no control (N): the press goes through
    assert got["passed"] == [False, False, False, False]
    # a press within 0.7 s of the question is the same double click, not an answer
    assert got["soon"] == [True, True, False, False]
    assert got["button"] == ["Update recommendations", "Update anyway", "Updating...", "Updating..."]


_PRESS_PAGE = """
const logged = [], ran = [];
let pending = 0, updating = false, busy = false, STEER_KIND = %(kind)s, controlStateReady = true, step = 'steer', now = 1000;
const performance = { now: () => now };
const CONFIG = { steeringMode: %(mode)s };
const attrs = {};
const els = { 'foot-status': { textContent: '', classList: { on: {}, toggle(c, v) { this.on[c] = !!v; } } },
              'apply-btn': { textContent: 'Update recommendations', disabled: false,
                             setAttribute(k, v) { attrs[k] = v; }, removeAttribute(k) { delete attrs[k]; } } };
const document = { getElementById: id => els[id] || null };
function logUiEvent(type, payload) { logged.push([type, payload]); }
function pendingChangeCount() { return pending; }
function currentStep() { return step; }
function selectedOnScreen() { return 0; }
function selectedCountText(n) { return ''; }
function somethingToReset() { return false; }
function canRequestList() { return true; }
let textReading = false, isStudyLocked = false, isFinalIterationPending = false;
function runBusy(fn) { ran.push(fn.name); }
function fetchAndRender() {}
const later = () => { now += 800; };   // the participant read the sentence
"""


def _press(mode, steps):
    names = ("footStatusText", "noChangeText", "holdsUpdateToAsk", "pressTooSoon", "mainButtonText", "pressUpdate",
             "renderControlState", "renderMainButton")
    kind = MODE_KIND.get(mode, "N" if mode == "none" else "S")
    script = (_PRESS_PAGE % {"kind": json.dumps(kind), "mode": json.dumps(mode)} + _ASK_CONSTS
              + "let noChangeAsked = false, noChangeAskedAt = 0, roundTouched = false;\n"
              + "\n".join(_function_source(n) for n in names) + "\n" + steps + """
        console.log(JSON.stringify({ status: els['foot-status'].textContent, asking: !!els['foot-status'].classList.on['is-asking-change'],
            pendingLook: !!els['foot-status'].classList.on['has-pending'], button: els['apply-btn'].textContent, ran, logged,
            describedby: attrs['aria-describedby'] || null }));""")
    return _node(script)


def _asked(mode, trigger="untouched"):
    return ["ui-event", {"action": "no-change-asked", "source": mode, "trigger": trigger}]


@needs_node
@pytest.mark.parametrize("mode", ["sliders", "text", "examples"])
def test_the_first_press_without_a_change_fetches_nothing_and_the_second_updates(mode):
    first = _press(mode, "pressUpdate();")
    assert first["ran"] == [] and first["button"] == "Update anyway"
    assert first["status"] == NO_CHANGE_SENTENCES[mode] and first["asking"] and not first["pendingLook"]
    assert first["logged"] == [_asked(mode)]
    assert first["describedby"] == "foot-status"             # the button is described by the sentence while it stands
    second = _press(mode, "pressUpdate(); later(); pressUpdate();")
    assert second["ran"] == ["fetchAndRender"] and len(second["logged"]) == 1          # asked once, then the list is fetched


@needs_node
@pytest.mark.parametrize("mode", ["sliders", "text", "examples"])
def test_a_double_click_does_not_answer_the_question(mode):
    # the second click of a double click, or a held Enter, comes before the sentence can be read: nothing is fetched
    got = _press(mode, "pressUpdate(); pressUpdate(); now += 300; pressUpdate();")
    assert got["ran"] == [] and got["button"] == "Update anyway" and len(got["logged"]) == 1
    # with something waiting there is no question, and the old guard (runBusy) takes care of a double click
    changed = _press(mode, "pending = 1; pressUpdate(); pressUpdate();")
    assert changed["ran"] == ["fetchAndRender", "fetchAndRender"] and changed["logged"] == []


@needs_node
@pytest.mark.parametrize("mode", ["sliders", "text", "examples"])
def test_a_change_after_the_question_takes_it_away_and_the_press_then_updates_at_once(mode):
    got = _press(mode, "pressUpdate(); pending = 1; renderControlState();")
    assert got["button"] == "Update recommendations" and not got["asking"] and "You have not" not in got["status"]
    assert got["describedby"] is None
    # S and T show the count of changes again, C shows nothing on its line (its card counts the movies)
    assert got["status"] == ("" if mode == "examples" else "1 change ready to apply")
    after = _press(mode, "pressUpdate(); pending = 1; renderControlState(); pressUpdate();")
    assert after["ran"] == ["fetchAndRender"] and len(after["logged"]) == 1          # no wait: this press answers nothing
    # the change taken back again: the next press asks again, now with the general sentence (something was touched)
    again = _press(mode, "pressUpdate(); pending = 1; renderControlState(); pending = 0; renderControlState(); pressUpdate();")
    assert again["ran"] == [] and again["button"] == "Update anyway" and again["status"] == GENERAL_SENTENCE
    assert again["logged"] == [_asked(mode), _asked(mode, "taken-back")]


@needs_node
def test_text_that_found_nothing_is_not_called_no_request():
    # T: a request was typed (it waited), the server found nothing for it, so nothing waits: the sentence must not say
    # that no request was written
    got = _press("text", "pending = 1; renderControlState(); pending = 0; renderControlState(); pressUpdate();")
    assert got["status"] == GENERAL_SENTENCE and got["logged"] == [_asked("text", "taken-back")] and got["ran"] == []


@needs_node
def test_a_press_with_a_change_waiting_or_on_a_page_without_a_control_or_while_busy_never_asks():
    with_change = _press("sliders", "pending = 2; pressUpdate();")
    assert with_change["ran"] == ["fetchAndRender"] and with_change["logged"] == []
    no_control = _press("none", "pressUpdate();")
    assert no_control["ran"] == ["fetchAndRender"] and no_control["logged"] == [] and no_control["button"] == "Update recommendations"
    # a request is running (a chip or a mark being removed): what waits is not known yet, the press does nothing
    busy = _press("text", "busy = true; pressUpdate();")
    assert busy["ran"] == [] and busy["logged"] == [] and busy["button"] == "Update recommendations"


@needs_node
def test_the_question_ends_with_the_step_and_with_a_new_list():
    left = _press("text", "pressUpdate(); step = 'select'; renderControlState();")
    assert left["button"] == "Update recommendations" and not left["asking"] and left["status"] == ""
    # a new list is a new round: the page forgets that it asked and that something was touched
    fetch = _function_source("fetchAndRender")
    done = fetch[fetch.index("data.status === 'success'"):][:500]
    assert "noChangeAsked = false;" in done and "roundTouched = false;" in done
    # the sentence has its own look on the line and never hides the button
    css = (Path(__file__).resolve().parents[3] / "server/static/study.css").read_text(encoding="utf-8")
    assert ".foot-status.is-asking-change { color: var(--warn); font-weight: 600; }" in css
    # the page shows no note with the list that follows: the question is the only notice (the comment says so)
    assert "no_change_message" not in SRC and "the page shows no note" in SRC
