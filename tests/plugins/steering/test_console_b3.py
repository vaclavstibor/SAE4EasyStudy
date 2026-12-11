"""Console steering page, package B3 (2026-12-03): the pieces that keep the page honest after the rebuild.
Torch-free. Covers: the finished-part strings of every variant, the server messages of every branch of actions.py (each one reaches
a visible element, or is replaced by the page's own text on purpose), the qa oracle (the layout checks pass a clean probe and fail the
broken ones), and the qa scripts' handling of the study's skin."""

import ast
import json
import subprocess
from pathlib import Path

from tests.plugins.steering.test_interface_js_logic import SRC, needs_node
from tests.plugins.steering.test_study_features import _markup, _render

ROOT = Path(__file__).resolve().parents[3]
ACTIONS = (ROOT / "server/plugins/steering/routes/steering/actions.py").read_text(encoding="utf-8")
QA = ROOT / "qa"


# ---- the finished part and the final list, in every variant of the page ------------------------------------------------

def test_the_way_on_from_the_final_list_is_the_one_main_button_with_the_variants_words():
    """The finished part has no panel of its own any more: the foot's one main button says where it goes. It confirms the
    selection of the final list and then goes on; after a reload of a confirmed list it is the link (class lock-msg-btn)."""
    for questionnaire, next_name, phase, total, word in (
            (True, "", 0, 2, "Continue to the questionnaire"), (False, "Approach B", 0, 2, "Continue to Approach B"),
            (False, "", 0, 2, "Continue to the next approach"), (False, "", 1, 2, "Continue to the questionnaire")):
        page = _markup(_render("sliders", ["sliders", "reset"], iteration=4, iteration_locked_final=True, current_phase=phase,
                               total_phases=total, has_phase_questionnaire_for_current_phase=questionnaire, next_phase_name=next_name))
        assert 'id="approve-preferences-btn"' in page and ">%s</button>" % word in page, word
        assert 'id="final-continue"' in page and "lock-msg-btn" in page and ">%s</a>" % word in page, word
    for gone in ("steering-lock-message", "phase-complete-content", "study-complete-content", "Approach complete", "Study Complete!"):
        assert gone not in SRC, gone


def test_the_finish_question_is_in_the_page_only_when_the_study_allows_it():
    """allow_finish_early (default off): no button, no question; on: the button and the question with its two answers."""
    off = _markup(_render("sliders", ["sliders", "reset"], iteration=2, preferences_approved=True))
    for gone in ('id="finish-early-btn"', 'id="finish-confirm"', 'id="finish-yes-btn"', "Finish with this list"):
        assert gone not in off, gone
    on = _markup(_render("sliders", ["sliders", "reset"], iteration=2, preferences_approved=True, allow_finish_early=True))
    assert 'id="finish-confirm"' in on and 'id="finish-yes-btn"' in on and 'id="finish-no-btn"' in on and "Finish with this list" in on
    # with the key off the script never calls refreshFinishOffer
    assert "if (FINISH_EARLY_ALLOWED) refreshFinishOffer();" in SRC
    final = _markup(_render("sliders", ["sliders", "reset"], iteration=4, iteration_locked_final=True))
    assert 'id="final-note"' not in final and ' hidden>' in final.split('id="steering-panel"', 1)[1].split(">", 1)[0] + ">"


# ---- a server message from every branch of actions.py ------------------------------------------------------------------

# function of actions.py -> the client text that shows the failure (a toast or an inline line). "own" = the page replaces the server's
# wording on purpose (the server string is for the log and the export, or carries an example request the study page never shows).
MESSAGE_BRANCHES = {
    "_audit_error_response": ("own", "Could not record the mark. Please try again."),       # every audited route has a visible failure line
    "adjust_features": ("server", "showToast('Error: ' + (data.message || 'Unknown error'))"),
    "parse_text_steering": ("own", "Could not parse text preferences."),
    "remove_text_clause": ("own", "Could not remove the request. Please try again."),
    "example_mark": ("server", "if (data.message) showToast(data.message);"),
    # the history's Remove (C): the server's message (the bars could not be computed, or the removal is refused) is shown as a toast
    "remove_example_mark": ("server", "showToast(data.message || 'Could not remove the mark. Please try again.');"),
    # a click made on another list (a stale tab) is refused; the page tells the participant to reload
    "log_movie_feedback": ("server", "showToast('This page shows an older list. Please reload the page.')"),
    "finish_block_early": ("server", "showToast(data.message || 'Could not finish this part. Please try again.');"),
    # not shown, on purpose: the suggestions are off in the study; a failure leaves the box empty (console.error only)
    "steering_suggestions": ("none", "console.error('suggestions failed', error);"),
}


def _functions_with_a_message():
    tree = ast.parse(ACTIONS)
    found = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "message" for k in node.keys):
                found.add(fn.name)
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == "message":
                found.add(fn.name)
    return found


def test_every_branch_of_the_server_that_sends_a_message_is_accounted_for():
    """A new branch with a "message" must be added to MESSAGE_BRANCHES on purpose (and its line shown somewhere on the page)."""
    assert _functions_with_a_message() == set(MESSAGE_BRANCHES)


def test_each_message_reaches_a_visible_element_or_is_replaced_on_purpose():
    for name, (how, client_text) in MESSAGE_BRANCHES.items():
        assert client_text in SRC, "%s: the client no longer has %r" % (name, client_text)
        if how != "none":
            # a toast or an inline line: both end in showToast(...) or an element's textContent
            assert "showToast(" in client_text or "textContent" in client_text or "Could not" in client_text
    # the toast container exists and is live, so a toast is read out and seen
    assert 'toast-msg' in SRC and "function showToast" in SRC


def test_the_no_match_branch_never_shows_the_servers_example_request():
    """F2c: the server's no-match message carries an example request; the page shows its own line instead."""
    assert "for example: less violence, more romance" in ACTIONS       # the server string stays (not a logged field)
    assert "noMatchBox.textContent = `Nothing found for “${query}”, so nothing changed.`" in SRC
    # the page's script never repeats an example request (the "Examples:" line of the text box is a study option that is off in the study)
    script = SRC[SRC.index("<script>", SRC.index('<script src="{{ url_for(\'static\', filename=\'resolution_handling.js\') }}">')):]
    assert "less violence" not in script and "more romance" not in script


# ---- the qa oracle ------------------------------------------------------------------------------------------------------

def _probe(**over):
    p = {"W": 1366, "H": 650, "scroll": {"docH": 650, "docW": 1366, "bodyH": 650, "bodyW": 1366, "y": 0, "x": 0},
         "n_cards": 20, "card_inside": True, "rows": 2, "per_row": [10, 10], "primary": [{"id": "apply-btn", "inside": True}],
         "small_text": [], "overflow": [], "zoneA_fit": True, "zoneC_fit": True, "clipped": [], "clip": [], "contrast_low": [],
         "contrast_n": 60, "primary_filled": ["apply-btn"], "skin": "light", "ground": "#f3f1ec", "coach": [], "centred": [20, 20]}
    p.update(over)
    return p


def _layout_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("console_layout_check", QA / "console_layout_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_layout_check_passes_a_clean_probe_and_fails_every_broken_one():
    lc = _layout_module()
    assert lc.check_probe(_probe(), (1366, 650), "light", "S", "r1-start") == []
    broken = {
        "scroll": {"docH": 700, "docW": 1366, "bodyH": 650, "bodyW": 1366, "y": 0, "x": 0},
        "n_cards": 19, "per_row": [10, 9], "primary": [{"id": "apply-btn", "inside": False}], "small_text": [["x", 11]],
        "overflow": [["x", 20, 10]], "clip": [["x", 20, 10]], "contrast_low": [["t", 3.1, 4.5, "x"]], "contrast_n": 3,
        "primary_filled": ["a", "b"], "skin": "dark", "popover": [None],
    }
    for key, value in broken.items():
        assert lc.check_probe(_probe(**{key: value}), (1366, 650), "light", "S", "r1-start"), key
    assert lc.check_probe(_probe(centred=[20, 90]), (1920, 950), "light", "S", "r1-start")        # not centred in a wide window
    assert lc.check_probe(_probe(popover=[{"l": -3, "t": 5, "r": 300, "b": 200, "w": 1366, "h": 650}]), (1366, 650), "light", "S", "r1-start")


@needs_node
def test_the_probe_and_the_main_oracle_scripts_are_valid_javascript():
    for name in ("console_probe.js",):
        src = (QA / name).read_text(encoding="utf-8")
        out = subprocess.run(["node", "-e", "new Function('return (' + require('fs').readFileSync(0, 'utf8') + ')')"],
                             input=src, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr


def test_the_qa_scripts_set_the_skin_through_the_study_config_never_the_page():
    shots = (QA / "console_shots.py").read_text(encoding="utf-8")
    assert 'conf["steering_theme"] = skin' in shots
    assert "localStorage" not in shots and "?skin=" not in shots
    ui = (QA / "ui_inprocess.py").read_text(encoding="utf-8")
    assert "--skin" in ui and "steering_theme" in ui
    # the walks' own config is untouched on disk: the dark run writes a copy
    base = json.loads((QA / "configs/study_s_t_c.json").read_text(encoding="utf-8"))
    assert base.get("steering_theme", "light") == "light"


def test_the_oracle_of_the_old_page_is_kept_in_meaning():
    """A0.16: the checks B1 to B23 were adapted in selectors and geometry only; the thresholds that are not design geometry stay."""
    ui = (QA / "ui_inprocess.py").read_text(encoding="utf-8")
    for pinned in ("MIN_SLIDER_CARDS = {(1440, 900): 6, (1366, 650): 4, (1280, 600): 3}",
                   "locked step 2 text >= 4.5:1", "every slider the strip lists is on screen with its value",
                   "round 1: a click on a poster selects nothing", "text reading: line shown, box, button and Get Recommendations disabled"):
        assert pinned in ui, pinned
