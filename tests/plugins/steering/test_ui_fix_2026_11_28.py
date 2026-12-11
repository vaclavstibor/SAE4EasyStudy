"""What is left of the UI fix of 2026-11-28 after the frame of 2026-12-11 (the frame itself is pinned in test_study_frame.py):
the natural-order titles, the word-start concept search, the mark buttons, the reset button, and the pages around the steering page."""

import re
from pathlib import Path

import pytest

from tests.plugins.steering.test_interface_js_logic import SRC, _function_source, _node, needs_node
from tests.plugins.steering.test_study_features import _markup, _render

ROOT = Path(__file__).resolve().parents[3]


def _pages(**extra):
    return {
        "S": _render("sliders", ["sliders", "reset"], block_goal="g", **extra),
        "T": _render("text", ["text", "reset"], block_goal="g", text_bridge_mode=True, **extra),
        "C": _render("examples", ["examples", "reset"], block_goal="g", **extra),
    }


def test_the_page_context_reads_the_option_and_the_study_config_sets_it():
    import json

    src = (ROOT / "server/plugins/steering/service/session_controller.py").read_text(encoding="utf-8")
    # 2026-12-11: the page no longer reads show_steering_history, text_examples or steering_theme (the keys stay in old configs)
    for gone in ('"show_steering_history"', '"text_examples"', '"steering_theme"'):
        assert gone not in src
    assert json.loads((ROOT / "qa/configs/study_s_t_c.json").read_text(encoding="utf-8"))["show_steering_history"] is False
    assert "show_steering_history" not in (ROOT / "qa/configs/study_s_vs_t.json").read_text(encoding="utf-8")


@needs_node
def test_natural_order_titles_on_the_page():
    got = _node(_function_source("naturalTitle") + """
        console.log(JSON.stringify(["Lion King, The (1994)", "Goofy Movie, A (1995)",
            "Secret World of Arrietty, The (Kari-gurashi no Arietti) (2010)", "Hate (Haine, La) (1995)",
            "Misérables, Les (1995)", "Good, the Bad and the Ugly, The (Buono, il brutto, il cattivo, Il) (1966)",
            "Se7en (a.k.a. Seven) (1995)", ""].map(naturalTitle)));""")
    assert got == ["The Lion King (1994)", "A Goofy Movie (1995)",
                   "The Secret World of Arrietty (Kari-gurashi no Arietti) (2010)", "Hate (Haine, La) (1995)",
                   "Les Misérables (1995)", "The Good, the Bad and the Ugly (Buono, il brutto, il cattivo, Il) (1966)",
                   "Se7en (a.k.a. Seven) (1995)", ""]
    cards = _function_source("renderRecommendations")
    assert 'data-title="${safeTitle}"' in cards  # the stored title (history, logs) is unchanged


def test_natural_order_titles_in_the_recall_aid():
    pytest.importorskip("flask_sqlalchemy")
    from server.plugins.steering.service import recall

    assert recall.natural_title("Lion King, The (1994)") == "The Lion King (1994)"
    assert recall.natural_title("Hate (Haine, La) (1995)") == "Hate (Haine, La) (1995)"
    html = recall.render_recall_html([{"name": "Approach A", "goal": "g", "items": [{"title": "Dead Zone, The (1983)", "url": ""}]}])
    assert "The Dead Zone (1983)" in html and "Dead Zone, The" not in html


@needs_node
def test_concept_search_matches_word_starts_only():
    script = """
        const window = {_currentFeatureIds: ['c1']};
        const ALL_CLUSTERS = [
            {id: 'c1', label: 'Cold War Thrillers', description: '', movie_count: 5},
            {id: 'c2', label: 'Romantic Comedy Classics', description: 'Heartwarming love stories', movie_count: 9},
            {id: 'c3', label: 'Post-War Dramas', description: '', movie_count: 3},
            {id: 'c4', label: 'Star Wars Saga', description: '', movie_count: 2},
            {id: 'c5', label: 'Space', description: 'Films about the war in space', movie_count: 1},
        ];
    """ + _function_source("clientSideSearch") + """
        console.log(JSON.stringify(clientSideSearch('war').map(r => [r.id, r.match_rank])));"""
    got = _node(script)
    ids = [i for i, _ in got]
    assert "c2" not in ids  # "heartwarming": inside a word
    assert set(ids) == {"c1", "c3", "c4", "c5"}
    assert ids[-1] == "c1"  # already shown last, as before
    assert dict(got)["c5"] == 6  # a description match ranks after the label matches


# ---- pass 2 (coordinator 2026-11-28): one-line step 1 and strip, no confirm toast, quieter Reset, small items -------

def test_no_toast_after_confirming_the_selection():
    assert "Selection confirmed. Continue to the next step." not in SRC
    assert "Selection confirmed. You can now continue." not in SRC


def test_reset_starts_disabled_and_follows_what_can_be_reset():
    for cond, html in _pages().items():
        assert 'id="reset-all-btn" disabled>Reset all controls</button>' in _markup(html), cond
    state = _function_source("renderControlState")
    assert "reset.disabled = !somethingToReset();" in state
    assert "if (loadedMidBlock) return true;" in _function_source("somethingToReset")


def test_the_plot_overlay_ends_with_an_ellipsis():
    css = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
    # the elicitation page's overlay (unchanged) clamps to --plot-lines; the steering card has no overlay any more: its plot
    # opens in the popover, which clamps at six lines and ends with an ellipsis (console, 2026-12-02)
    assert re.search(r"-webkit-line-clamp: var\(--plot-lines, \d+\);\s+text-overflow: ellipsis;", css)
    assert re.search(r"\.movie-popover-plot \{[^}]*-webkit-line-clamp: 6;[^}]*overflow: hidden;", css)
    assert "clampPlots" not in SRC and "--plot-lines" not in SRC
    elic = (ROOT / "server/platform/participant_flow/templates/preference_elicitation.html").read_text(encoding="utf-8")
    assert "card.style.setProperty('--plot-lines'" in elic


def test_elicitation_has_one_heading_and_an_opaque_footer():
    elic = (ROOT / "server/platform/participant_flow/templates/preference_elicitation.html").read_text(encoding="utf-8")
    assert "Choose films you would enjoy" not in elic and "{{ header }}" in elic
    css = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
    # rebuild 2026-11-28: the bar at the bottom of the page (class sticky-foot, still also actions-card)
    assert 'class="sticky-foot actions-card"' in elic
    block = css[css.index(".sticky-foot {"):]
    block = block[: block.index("}")]
    assert "background: var(--surface);" in block and "backdrop-filter" not in block


def test_questionnaire_marks_missing_answers_without_changing_validation():
    page = (ROOT / "server/platform/participant_flow/templates/final_questionnaire.html").read_text(encoding="utf-8")
    assert 'formEl?.addEventListener("invalid"' in page and 'classList.add("q-missing")' in page
    assert "preventDefault" not in page.split('formEl?.addEventListener("invalid"', 1)[1].split("}, true);", 1)[0]


def test_the_end_page_says_the_tab_can_be_closed_on_direct_entry_only():
    page = (ROOT / "server/platform/participant_flow/templates/finish.html").read_text(encoding="utf-8")
    note = page.index('id="finish-close-note">You can close this tab now.</p>')
    assert page.rindex("{% if not (prolific_pid is defined and prolific_pid is not none) %}", 0, note) > 0


def test_the_text_box_has_no_examples_whatever_the_old_option_says():
    """2026-12-11 (supervisor): one box, its label and Apply. The old option text_examples is ignored; no example, no hint line."""
    for extra in ({}, {"text_examples": True}, {"text_examples": False}):
        page = _markup(_render("text", ["text", "reset"], text_bridge_mode=True, **extra))
        assert "Examples:" not in page and "less violence" not in page and "text-steering-example" not in page
        assert 'id="text-input-counter"' in page and "Press Enter to apply." not in page
    # the counter says nothing before the first character
    assert "length ? `${length} / ${TEXT_STEERING_MAX_CHARS}` : ''" in SRC


def test_mark_buttons_keep_their_text_and_draw_the_signs_in_css():
    bar = _function_source("markBarHtml")
    assert "'More like this'" in bar and "'Less like this'" in bar and "▲" not in bar and "▼" not in bar
    css = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
    assert ".mark-btn::before {" in css and ".mark-btn.mark-less::before" in css
    # green means "selected" only: the "more" state of a mark is the blue of the shared tokens
    assert ".mark-btn.mark-more.active { background: var(--more);" in css
    assert ".text-bridge-bar.pos { background: var(--more); }" in css


def test_the_page_has_one_history_slot_and_the_moved_sliders_live_in_it():
    """show_steering_history stays in the study config for the export; the page has no panel of its own: Previous adjustments is the
    one slot, in all three, and a concept that acts is listed there (with its slider), not in the grid."""
    for cond, html in _pages().items():
        assert 'id="activity-history-panel"' not in _markup(html), cond
        assert _markup(html).count('id="prev-adjustments"') == 1, cond
        assert "keepMovedSliders" not in html and "keepMovedSlidersOnScreen" not in html, cond
    assert "movedConceptIds()" in _function_source("renderPrevAdjustments")
