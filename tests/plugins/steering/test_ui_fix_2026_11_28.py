"""UI fix of 2026-11-28 (docs/plan-2026-11-26/UI_REVIEW_2026-11-28.md): the steering page's frame, the footer's state
line, the natural-order titles, the word-start concept search, the hidden history panel (study option) and the
note that once squeezed the list. Rendered with jinja; the pure JS runs in node. The geometry itself (list width with
the note, Get Recommendations in view, ranking cells) is checked in a real browser by qa/ui_inprocess.py --check."""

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


def test_the_no_change_note_is_a_full_width_line_outside_the_lists_row():
    """M1: in the list's flex row the note squeezed the list to 48 px; it now sits above the row, in every condition."""
    for cond, html in _pages().items():
        page = _markup(html)
        note = page.index('id="no-change-note"')
        row = page.index('class="recommendations-row')
        assert note < row, cond
        assert page.index('id="list-basis"') < row, cond
        assert page.count('id="no-change-note"') == 1, cond


def test_one_frame_in_every_condition_with_the_footer_outside_the_scrolling_control():
    for cond, html in _pages().items():
        page = _markup(html)
        target = page.index('id="steering-lock-target"')
        footer = page.index('id="control-footer"')
        assert target < footer < page.index('id="apply-btn"'), cond
        assert footer < page.index('id="undo-btn"') and 'id="control-state"' in page, cond
        # the footer is inside the steering panel, so the lock overlay still covers it
        panel = page.index('id="steering-panel"')
        assert panel < footer < page.index("</aside>"), cond
        assert "Round <span id=\"current-iteration\">1</span> of 3" in page, cond
        assert 'id="part-label">Part 1 of 2</span>' in page, cond  # the test render has two phases
    # the old height test that made the column sticky only when it fitted is gone
    assert "classList.toggle('fits'" not in SRC


def test_the_three_instructions_have_about_the_same_length():
    words = []
    for cond, html in _pages().items():
        text = re.search(r'<p class="steering-instructions"[^>]*>(.*?)</p>', _markup(html), re.S).group(1)
        words.append(len(text.split()))
    assert max(words) - min(words) <= 3, words


def test_the_final_list_hides_step_two_and_says_it_is_the_last_selection():
    page = _markup(_render("sliders", ["sliders", "reset"], iteration=4, iteration_locked_final=True))
    assert "Final list" in page and "This is the last selection in this part." in page
    assert 'class="control-column console is-final' in page  # the console classes follow (2026-12-02)
    # rebuild 2026-11-28: "Final list:" is the heading's step label, as "Step 1" is in rounds 1 to 3
    assert 'Final list:</span>select movies you would consider watching' in _function_source("showFinalListCopy")
    assert 'id="final-note"' in page  # step 2 gives way to the note that this is the last selection


def test_the_history_panel_is_a_study_option_and_off_keeps_moved_sliders_on_screen():
    for cond, html in _pages().items():
        assert 'id="activity-history-panel"' in _markup(html), cond  # default: as before
        assert "keepMovedSliders: false" in html, cond
    for cond, html in _pages(show_steering_history=False).items():
        assert 'id="activity-history-panel"' not in _markup(html), cond
        assert "keepMovedSliders: true" in html, cond
    render = _function_source("renderActivityHistory")
    assert "if (!panel || !container || !countBadge) return;" in render
    keep = _function_source("keepMovedSlidersOnScreen")
    assert "sentAdjustments" in keep and "wireFeatureControl(fid)" in keep
    assert "keepMovedSlidersOnScreen();" in _function_source("fetchAndRender")


def test_the_page_context_reads_the_option_and_the_study_config_sets_it():
    import json

    src = (ROOT / "server/plugins/steering/service/session_controller.py").read_text(encoding="utf-8")
    assert '"show_steering_history": conf.get("show_steering_history", True) is not False' in src
    assert json.loads((ROOT / "qa/configs/study_s_t_c.json").read_text(encoding="utf-8"))["show_steering_history"] is False
    assert "show_steering_history" not in (ROOT / "qa/configs/study_s_vs_t.json").read_text(encoding="utf-8")


@needs_node
def test_the_state_line():
    got = _node(_function_source("controlStateText") + """
        console.log(JSON.stringify([controlStateText(true, 3), controlStateText(false, 0),
                                    controlStateText(false, 1), controlStateText(false, 4)]));""")
    assert got == ["Finish step 1 first.", "No changes to apply yet.", "1 change waits for Get Recommendations.",
                   "4 changes wait for Get Recommendations."]
    assert "Your request was applied." not in SRC  # nothing says "applied" before the list has changed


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


def test_mark_buttons_keep_their_text_and_draw_the_arrows_in_css():
    bar = _function_source("markBarHtml")
    assert "'More like this'" in bar and "'Less like this'" in bar and "▲" not in bar and "▼" not in bar
    css = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
    # rebuild 2026-11-28: the marks are drawn with CSS, not text glyphs (console 2026-12-03: a plus and a minus, as in the mock-up)
    assert "body.steer-page .mark-btn::before {" in css and ".mark-btn.mark-less::before" in css
    # green means "selected" only: the "more" state of a mark is not the selection green
    assert ".mark-btn.mark-more.active { background: var(--sk-more);" in css  # the skin's own blue (console, 2026-12-02)
    assert ".text-bridge-bar.pos { background: var(--sk-more); }" in css


# ---- pass 2 (coordinator 2026-11-28): one-line step 1 and strip, no confirm toast, quieter Reset, small items -------

@needs_node
def test_the_confirmed_step_one_counts_the_selected_movies():
    got = _node(_function_source("selectedCountText") + """
        console.log(JSON.stringify([selectedCountText(0), selectedCountText(1), selectedCountText(3)]));""")
    assert got == ["0 movies selected", "1 movie selected", "3 movies selected"]
    for cond, html in _pages().items():
        page = _markup(html)
        assert 'id="approval-count"' in page and ">I'm done with the selection</button>" in page, cond


def test_no_toast_after_confirming_the_selection():
    assert "Selection confirmed. Continue to the next step." not in SRC
    assert "Selection confirmed. You can now continue." not in SRC


def test_the_strip_is_one_line_without_bars():
    strip = _function_source("listBasisHtml")
    assert "conceptBarsHtml" not in strip and "text-bridge" not in strip
    assert strip.count("list-basis-line") == 1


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


def test_the_text_examples_follow_the_study_option():
    """Q2 (author 2026-11-28): the three-way study keeps the hint and "Press Enter to apply." and drops the examples."""
    examples = "Examples: “epic historical war movies” · “make it scarier” · “less violence, more romance”. "
    on = _markup(_render("text", ["text", "reset"], text_bridge_mode=True))
    off = _markup(_render("text", ["text", "reset"], text_bridge_mode=True, text_examples=False))
    # rebuild 2026-11-28: the example line is part of the hint (a span), as in the approved mockup
    assert 'id="text-steering-example">' + examples + "Press Enter to apply.</span>" in on  # default: as before
    assert 'id="text-steering-example">Press Enter to apply.</span>' in off and "Examples:" not in off
    assert "Not sure what to write? Start from your goal" in off and 'id="text-input-counter"' in off
    src = (ROOT / "server/plugins/steering/service/session_controller.py").read_text(encoding="utf-8")
    assert '"text_examples": conf.get("text_examples", True) is not False' in src

