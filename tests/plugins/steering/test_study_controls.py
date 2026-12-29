"""The three controls and Previous adjustments (2026-12-11). Torch-free and without a browser: the pure functions are cut out of the
template and run in node; the rest checks the rendered markup and the stylesheet.

S: two columns of slim rows, the scale printed once per column, five ticks, the number hidden but kept; T: one box, a label and Apply;
C: one line of counts; Previous adjustments: one collapsed slot in the same place in all three, editable through the controls' own
events. The frozen parts are pinned here too: the slider value range and its steps, the events of a slider move."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from tests.plugins.steering.test_interface_js_logic import SRC, _function_source, _node, needs_node
from tests.plugins.steering.test_study_features import _markup, _render

ROOT = Path(__file__).resolve().parents[3]
CSS = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
SECTION11 = CSS[CSS.index("/* ---- 11 steering page"): CSS.index("/* ---- 12 questionnaires")]
CONTROLS = SECTION11[SECTION11.index("/* 11d the three controls"):]

KINDS = {
    "S": ("sliders", ["sliders", "reset"], {}),
    "T": ("text", ["text", "reset"], {"text_bridge_mode": True}),
    "C": ("examples", ["examples", "reset"], {}),
}


def _page(kind, steer=True, raw=False, **extra):
    mode, mods, own = KINDS[kind]
    state = {"preferences_approved": True, "iteration": 2} if steer else {}
    html = _render(mode, mods, block_goal="A light comedy", **own, **state, **extra)
    return html if raw else _markup(html)


# The functions a slider card needs, with the page's constants (the template defines them at its top level).
CARD = ("const SLIDER_CENTER = 200, SLIDER_MAX = 400, SLIDER_SCALE = 200; const CONFIG = {steeringMode: 'sliders'};"
        "const LIMITED_NAME_IDS = new Set(['feature_9']);"
        "function isToggleMode() { return CONFIG.steeringMode === 'toggles'; }"
        + "".join(_function_source(n) for n in (
            "escapeText", "labelText", "snapAdjustmentValue", "sliderRawFromAdjustment", "adjustmentFromSliderRaw", "formatAdjustmentValue",
            "sliderWord", "valueHtml", "toggleControlsHtml", "sliderControlHtml", "sliderTrackHtml", "evidenceMarkHtml",
            "labelName", "infoButtonHtml", "sliderLabelHtml", "sliderCardHtml")))


# ---- frozen: the value range and the steps ------------------------------------------------------------------------------------

@needs_node
def test_the_slider_value_range_and_steps_are_the_old_ones():
    """raw 0 to 400 in steps of 10 is -1 to +1 in steps of 0.05; the middle is 200. Nothing of that moved with the new look."""
    got = _node(CARD + """
        const rows = [];
        for (let raw = 0; raw <= 400; raw += 10) {
            const v = adjustmentFromSliderRaw(raw);
            rows.push([raw, v, sliderRawFromAdjustment(v)]);
        }
        console.log(JSON.stringify({rows, snap: [snapAdjustmentValue(0.52), snapAdjustmentValue(1.4), snapAdjustmentValue(-2), snapAdjustmentValue(0.02)]}));""")
    assert [r[0] for r in got["rows"]] == list(range(0, 401, 10)) and got["rows"][0][1] == -1 and got["rows"][20][1] == 0 and got["rows"][-1][1] == 1
    assert all(abs(raw - back) < 1e-9 for raw, _, back in got["rows"])                         # the round trip is exact (to float noise)
    steps = [round(b[1] - a[1], 10) for a, b in zip(got["rows"], got["rows"][1:])]
    assert set(steps) == {0.05}
    assert got["snap"] == [0.5, 1, -1, 0]
    assert "const SLIDER_CENTER = 200;" in SRC and "const SLIDER_MAX    = 400;" in SRC and "const SLIDER_SCALE  = 200;" in SRC


@pytest.mark.parametrize("name", ["S"])
def test_the_range_input_keeps_its_range_its_step_and_its_name(name):
    page = _page(name)
    for fid, label in (("cluster_1", "Space"), ("cluster_2", "Noir")):
        tag = re.search(r'<input\s[^>]*id="slider-%s"[^>]*>' % fid, page).group(0)
        assert 'type="range"' in tag and 'min="0"' in tag and 'max="400"' in tag and 'step="10"' in tag and 'value="200"' in tag
        assert 'aria-label="%s"' % label in tag and 'aria-valuetext="No change"' in tag and 'data-feature-id="%s"' % fid in tag


def test_the_number_is_kept_in_the_page_but_not_shown():
    page = _page("S")
    assert page.count('class="slider-value"') == 2
    for fid in ("cluster_1", "cluster_2"):
        assert re.search(r'<div class="slider-value" id="slider-value-%s" hidden>0\.00</div>' % fid, page)
    assert 'hidden>${displayValue}</div>' in _function_source("valueHtml")
    assert "display.textContent = formatAdjustmentValue(clamped)" in _function_source("syncSlider")   # kept up to date, for the logs
    # the logs read featureAdjustments (the numbers), not what is on screen
    assert "before: change.before, after: change.after" in _function_source("recordSliderChange")


# ---- S: the words, the scale, the ticks ---------------------------------------------------------------------------------------

@needs_node
def test_the_words_of_a_slider_follow_the_thresholds_of_the_earlier_page():
    got = _node(CARD + """
        const vs = [0, 0.05, 0.3, 0.35, 0.65, 0.7, 1, -0.05, -0.3, -0.35, -0.65, -0.7, -1];
        console.log(JSON.stringify(vs.map(v => [v, sliderWord(v)])));""")
    assert dict((v, w) for v, w in got) == {0: "No change", 0.05: "A little more", 0.3: "A little more", 0.35: "More", 0.65: "More", 0.7: "Much more",
                                            1: "Much more", -0.05: "A little less", -0.3: "A little less", -0.35: "Less", -0.65: "Less",
                                            -0.7: "Much less", -1: "Much less"}


@needs_node
def test_a_concept_row_has_its_name_first_the_track_with_five_ticks_and_the_hidden_number():
    got = _node(CARD + """
        console.log(JSON.stringify([sliderCardHtml('cluster_7', 'Rock & <b>Roll</b>', 'Loud "music"', 0.65, false, 'prev-slider'),
                                    sliderCardHtml('cluster_8', 'Quiet', '', 0, true, ''),
                                    sliderCardHtml('feature_9', "Heist \u00b7 e.g. Ocean's <Eleven>", 'Heist', 0, false, ''),
                                    infoButtonHtml('feature_3', 'Space \u00b7 e.g. Alien', 'Movies set in space', 'search-slider-info-')]));""")
    moved, quiet, cued, in_search = got
    assert moved.index('class="slider-label"') < moved.index('class="slider-track"') < moved.index('class="slider-ticks"') < moved.index("slider-value")
    assert '<div class="slider-label"><span class="slider-name">Rock &amp; &lt;b&gt;Roll&lt;/b&gt;</span>' in moved   # the name is text, not markup
    # after the name: the (i) that opens what the slider does (the author, 2026-12-17). It has no text of its own, the
    # description is escaped, and the card has no tooltip of its own any more
    assert ('</span><button type="button" class="info-btn" id="slider-info-cluster_7" data-info-for="cluster_7" '
            'data-info="Loud &quot;music&quot;" aria-label="About Rock &amp; &lt;b&gt;Roll&lt;/b&gt;"></button></div>') in moved
    assert "title=" not in moved and "info-btn" not in quiet                                          # no description: no (i)
    assert "info-btn" not in cued                                                                     # a description that only repeats the name
    assert in_search == ('<button type="button" class="info-btn" id="search-slider-info-feature_3" data-info-for="feature_3" '
                         'data-info="Movies set in space" aria-label="About Space"></button>')
    assert 'id="slider-card-cluster_7"' in moved and 'id="slider-cluster_7"' in moved and 'value="330"' in moved
    assert 'aria-valuetext="More"' in moved and 'data-word="More"' in moved and "active-boost" in moved and "prev-slider" in moved
    assert moved.count("<i>") + moved.count('<i class="mid">') == 5 and moved.count('<i class="mid">') == 1
    assert 'data-word=""' in quiet and 'aria-valuetext="No change"' in quiet and "disabled" in quiet and "slider-readonly" in quiet and "active-" not in quiet
    assert 'hidden>+0.65</div>' in moved
    # a name shared by several features: the example movie goes on a line of its own, as text
    # (feature_9 is listed with limited evidence in this extraction: its mark follows the name, before the cue)
    assert ('<div class="slider-label"><span class="slider-name">Heist</span><span class="name-mark" title="This name is less certain.">\u00b0</span>'
            '<span class="slider-cue">e.g. Ocean&#39;s &lt;Eleven&gt;</span></div>') in cued
    assert "name-mark" not in moved and "name-mark" not in quiet


def test_the_scale_is_printed_once_per_column_and_not_under_every_slider():
    page = _page("S")
    assert page.count('class="slider-scale-col"') == 2
    assert page.count("Much less") == 2
    scale = page[page.index('class="slider-scale"'):page.index('id="feature-search-results"')]
    assert 'class="slider-scale" aria-hidden="true"' in page                                        # the words are for the eye; aria-valuetext reads them
    assert scale.count("<span>Much less</span>") == 2 and scale.count("<span>No change</span>") == 2 and scale.count("<span>Much more</span>") == 2
    card = page[page.index('id="slider-card-cluster_1"'):page.index('id="slider-card-cluster_2"')]
    assert "Much less" not in card
    assert 'class="slider-ticks" aria-hidden="true"><i></i><i></i><i class="mid"></i><i></i><i></i></div>' in card


def test_the_stylesheet_lays_the_rows_out_in_two_columns_with_the_scale_over_the_same_columns():
    for rule in (".slider-scale, .sliders-grid, .prev-sliders { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 40px; }",
                 ".sliders-grid { grid-auto-flow: column; grid-template-rows: repeat(var(--srows, 8), auto);",
                 ".slider-scale { position: sticky;"):
        assert rule in CONTROLS, rule
    assert "height: 28px" in CONTROLS[CONTROLS.index(".slider-control {"):][:520]               # the touch target is at least 28 px
    assert "pointer-events: none" in CONTROLS[CONTROLS.index(".slider-ticks {"):][:200]           # the ticks never block a click on the track
    assert ".slider-ticks i.mid { height: 8px;" in CONTROLS and ".slider-ticks i { position: absolute; top: 0; width: 1px; height: 5px;" in CONTROLS
    # the fill runs from the middle (lo/hi are the thumb and the middle, whichever is lower)
    assert "min(var(--p), 0.5)" in CONTROLS and "max(var(--p), 0.5)" in CONTROLS
    assert ".slider-control:focus-visible::-webkit-slider-thumb" in CONTROLS and ".slider-control:focus-visible::-moz-range-thumb" in CONTROLS
    assert "content: attr(data-word)" in CONTROLS
    # narrow windows: one column
    assert "@media (max-width: 899.98px)" in CONTROLS and ".sliders-grid { grid-auto-flow: row; grid-template-rows: none; }" in CONTROLS
    # the control has no height of its own, no inner scroll and no second token set
    # (C's read-only request line is the one place that scrolls, sideways: checked in the test of C below)
    assert "overflow: auto" not in CONTROLS and "--sk-" not in CONTROLS and "max-height" not in CONTROLS


def test_the_search_is_one_field_one_button_and_a_way_back():
    page = _page("S")
    assert 'placeholder="Search concepts, e.g. war"' in page and 'id="feature-search-btn" class="btn small">Search</button>' in page
    assert re.search(r'<button type="button" id="feature-search-back" hidden>Back to the 16 concepts</button>', page)
    assert page.count('id="feature-search-input"') == 1 and "sk-shint" not in page
    # the results replace the columns (the stylesheet), and the way back is an empty search: no event of its own, no new history entry
    assert "#sliders-section.is-searching #sliders-container { display: none; }" in CONTROLS
    code = SRC[SRC.index("getElementById('feature-search-back')?.addEventListener"):][:300]
    assert "input.value = ''" in code and "executeSearch();" in code and "searchQueryHistory" not in code
    # the search itself is the one of the earlier page (the catalogue and the query log are unchanged)
    assert "clientSideSearch(q)" in SRC and "searchQueryHistory.push({" in SRC


# ---- T and C ----------------------------------------------------------------------------------------------------------------

def test_t_is_one_box_a_label_and_apply():
    page = _page("T")
    for name in ('id="text-input"', 'id="text-input-counter"', 'id="parse-text-btn"', 'id="text-reading"', 'id="text-steering-no-match"', 'id="detected-tags-container"'):
        assert page.count(name) == 1, name
    assert '<label class="ctl-label" for="text-input">Your request</label>' in page and ">Apply</button>" in page
    assert 'placeholder="Type what you want more or less of"' in page and 'maxlength="200"' in page
    for gone in ("Examples:", "Press Enter to apply", "Not sure what to write", "text-requests", "sk-ghost", "Mark a movie and the concepts"):
        assert gone not in page, gone
    # one line (2026-12-17): a text input of 40px with Apply beside it at the same height; Enter applies
    tag = re.search(r'<input\s[^>]*id="text-input"[^>]*>', page).group(0)
    assert 'type="text"' in tag and 'autocomplete="off"' in tag and "<textarea" not in page
    assert ".ctl-input input#text-input { flex: 1; min-width: 0; height: 40px;" in CONTROLS and ".ctl-input .btn { flex: none; height: 40px; }" in CONTROLS
    assert "event.key === 'Enter' && !event.isComposing" in SRC
    # the content of the card is a centred column of 640px, in T and in C
    assert ".text-steering, .example-steering { display: flex; flex-direction: column; gap: 8px; width: 100%; max-width: 640px; margin: 0 auto; }" in CONTROLS
    # what to write (the author, 2026-12-17): one grey italic line under the box and as wide as it, with one example; the
    # box names it as its description
    hint = '<p class="ctl-hint" id="text-input-hint">What kind of movie? A genre, mood or theme, e.g. “more feel-good comedies, less romance”.</p>'
    assert page.count(hint) == 1 and page.count("ctl-hint") == 1 and 'aria-describedby="text-input-hint"' in tag
    box = page[page.index('<div class="ctl-input">'):page.index('id="text-reading"')]
    assert box.index('id="text-input"') < box.index('id="parse-text-btn"') < box.index('id="text-input-hint"')
    assert ".text-steering .ctl-input { display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 8px; row-gap: 5px; }" in CONTROLS
    assert ".ctl-hint { grid-column: 1; margin: 0; font-size: 12.5px; line-height: 1.35; font-style: italic; color: var(--muted); }" in CONTROLS
    assert "ctl-hint" not in _page("C") and "ctl-hint" not in _page("S")                             # the text interface only
    # nothing in the counter before the first character; the box keeps its limit
    assert "length ? `${length} / ${TEXT_STEERING_MAX_CHARS}` : ''" in SRC and 'class="ctl-count"></span>' in page
    assert ".ctl-count:empty { display: none; }" in CONTROLS and ".detected-tags:empty { display: none; }" in CONTROLS
    # the line that says nothing was found is the page's own (it never shows the server's example request)
    assert "Nothing found for “${query}”, so nothing changed." in SRC


def test_c_is_the_card_of_t_with_a_read_only_line_and_the_marks_are_on_the_cards():
    """2026-12-17 (the author's mockup): the same component as T. A heading "Your request" with a counter of movies at its
    right, and in the place of the box a read-only line of 40px on a light grey ground that names the movies marked."""
    page = _page("C")
    assert page.count('id="example-marks-count"') == 1 and page.count('id="example-request"') == 1
    assert '<span class="ctl-label" id="example-request-label">Your request</span><span id="example-marks-count" class="ctl-count" role="status"></span>' in page
    assert ('<div class="request-box" id="example-request" role="group" aria-labelledby="example-request-label" tabindex="0">'
            '<span class="request-empty">No movies marked yet.</span></div>') in page
    assert "More: 0, Less: 0" not in page
    box = page[page.index('id="example-steering"'):page.index("</section>", page.index('id="example-steering"'))]
    assert len(re.findall(r"<(?:button|input|select|textarea|a)\b", box)) == 0                    # nothing to press there
    assert 'id="sliders-container"' not in page and 'id="text-input"' not in page and 'type="range"' not in page
    for gone in ("example-stats", "sk-stat", "sk-ghost"):
        assert gone not in page
    # the box: at least 40px, light grey; "More like" and "Less like" are rows of their own, one under the other, and a
    # row that does not fit goes on in a further line: nothing scrolls sideways (the author, 2026-12-29: the one line that
    # scrolled hid one of the two parts)
    rule = CONTROLS[CONTROLS.index(".request-box {"):]
    rule = rule[:rule.index("}")]
    for part in ("min-height: 40px;", "background: var(--bg);", "flex-direction: column;"):
        assert part in rule, part
    for gone in ("white-space: nowrap", "overflow-x"):
        assert gone not in rule, gone
    assert not re.search(r"(?<!min-)height: 40px", rule)               # no fixed height: the box grows with its rows
    assert ".request-box::-webkit-scrollbar" not in CONTROLS
    row = CONTROLS[CONTROLS.index(".request-part {"):]
    row = row[:row.index("}")]
    assert "display: grid;" in row and "minmax(0, 1fr)" in row          # the tags take the rest of the row and wrap in it
    # every movie is a tag in a frame, like the tags of a text request (the author, 2026-12-29): a row of tags wraps, a
    # tag is never wider than its row, and it has the colours of its direction
    tags = CONTROLS[CONTROLS.index(".request-chips {"):]
    assert "flex-wrap: wrap;" in tags[:tags.index("}")]
    chip = CONTROLS[CONTROLS.index(".request-chip {"):]
    chip = chip[:chip.index("}")]
    for part in ("max-width: 100%;", "text-overflow: ellipsis;", "border-radius: 999px;", "height: 26px;", "font-weight: 600;"):
        assert part in chip, part
    assert ".request-part.more .request-chip { background: var(--more-tint); color: var(--more); border-color: var(--more); }" in CONTROLS
    assert ".request-part.less .request-chip { background: var(--less-tint); color: var(--less); border-color: var(--less); }" in CONTROLS
    # the same frame and colours as the text request's tags
    text_tag = CONTROLS[CONTROLS.index(".text-request-chip {"):]
    text_tag = text_tag[:text_tag.index("}")]
    for part in ("border-radius: 999px;", "font-size: 13px;", "font-weight: 600;", "border: 1px solid var(--line-strong);"):
        assert part in text_tag and part in chip, part
    # one row of tags is as tall as the empty box: 26px of tags and 2 x 6px of padding, inside a 1px border (40px)
    assert "padding: 6px 10px;" in rule
    # the colours of the two parts are the colours of the bars
    assert ".request-part.more b, .request-part.more .tri { color: var(--more); }" in CONTROLS
    assert ".request-part.less b, .request-part.less .tri { color: var(--less); }" in CONTROLS


@needs_node
def test_the_counter_of_c_counts_the_movies_in_the_request():
    got = _node(_function_source("marksCountText") + """
        console.log(JSON.stringify([marksCountText(0), marksCountText(1), marksCountText(9)]));""")
    assert got == ["", "1 movie", "9 movies"]


# ---- Previous adjustments: one slot, three bodies -----------------------------------------------------------------------------

HISTORY = CARD + "".join(_function_source(n) for n in ("naturalTitle", "historyBody"))


@pytest.mark.parametrize("kind", ["S", "T", "C"])
def test_the_slot_is_one_collapsed_details_in_the_same_place_with_undo_and_reset_inside(kind):
    page = _page(kind)
    block = page[page.index('<details class="panel prev-adjustments"'):page.index("</details>")]
    assert "<details" in block and " open" not in block.split(">", 1)[0]                         # collapsed
    assert '<summary id="prev-adjustments-summary" data-count="0">Previous adjustments</summary>' in block   # the text the click log reads never changes
    assert 'id="prev-adjustments-body"' in block and 'id="undo-btn"' in block and 'id="reset-all-btn"' in block
    assert page.index('id="steering-panel"') < page.index('id="prev-adjustments"') and 'id="steer-foot"' not in page   # last region
    assert "{% if" not in block


@needs_node
def test_the_body_of_the_history_for_each_interface():
    got = _node(HISTORY + """
        const chips = ['<span class="text-request-chip" data-sign="1">more: space</span>'];
        const marks = [{round: 1, movie_id: 7, title: 'Matrix, The (1999)', direction: 1}, {round: 2, movie_id: 9, title: '<i>Alien</i> (1979)', direction: -1}];
        console.log(JSON.stringify({
            empty: historyBody({}),
            s: historyBody({sliders: [{id: 'cluster_3', label: 'War', description: 'War movies', value: -0.5}]}),
            t: historyBody({requests: chips}),
            c: historyBody({marks, editable: true}),
            cro: historyBody({marks, editable: false}),
        }));""")
    assert got["empty"] == {"html": '<p class="prev-empty">Nothing adjusted yet.</p>', "count": 0}
    s = got["s"]
    assert s["count"] == 1 and 'id="slider-cluster_3"' in s["html"] and 'data-remove-slider="cluster_3"' in s["html"] and 'data-word="Less"' in s["html"]
    assert 'aria-label="Remove War"' in s["html"] and "prev-slider" in s["html"]
    assert got["t"]["count"] == 1 and "more: space" in got["t"]["html"]
    c = got["c"]
    assert c["count"] == 2 and c["html"].count("prev-remove") == 2 and 'data-remove-mark="1:7"' in c["html"] and 'data-remove-mark="2:9"' in c["html"]
    assert "The Matrix (1999)" in c["html"] and "&lt;i&gt;Alien&lt;/i&gt;" in c["html"] and "<i>" not in c["html"]
    assert c["html"].index("more") < c["html"].index("less")                                      # oldest first, with its direction in words
    # without click_history_editable: counts only, nothing to press
    assert got["cro"] == {"html": '<p class="prev-line">Earlier: 1 more, 1 less</p>', "count": 2}


def test_the_history_is_filled_from_what_acts_and_never_lists_a_concept_twice():
    body = _function_source("renderPrevAdjustments")
    assert "movedConceptIds()" in body and "#sliders-container #slider-card-${fid}" in body and ".remove()" in body    # one place per concept
    assert "wireFeatureControl(f.id)" in body                                                    # the same listeners as a tile of the grid
    assert "setAttribute('data-count'" in body and "requestChips()" in body and "clickHistory" in body
    assert "Object.keys(sentAdjustments)" in _function_source("movedConceptIds")                # what the last list was made with
    # the grid never shows a concept that acts
    assert "acting.has(String(f.id))" in _function_source("rebuildSliderGrid")
    fetch = _function_source("fetchAndRender")
    assert "renderPrevAdjustments();" in fetch and "history.open = false" in fetch               # redrawn and collapsed again for the next list
    assert "renderPrevAdjustments();" in SRC[SRC.index("controlStateReady = true;"):][:80]         # and drawn at load (a reload restores T and C)
    assert "renderPrevAdjustments();" in _function_source("resetAllControls")


def test_editing_the_history_fires_the_events_of_the_controls_themselves():
    # S: a history slider is wired like a tile of the grid (its change event is the slider-change event); Remove is a slider-change too
    assert "slider.addEventListener('change', () => recordSliderChange(featureId))" in _function_source("wireFeatureControl")
    remove = _function_source("removeMovedSlider")
    assert "featureAdjustments[fid] = 0" in remove and "recordSliderChange(fid, 'remove')" in remove
    record = _function_source("recordSliderChange")
    assert "logUiEvent('ui-event', { action: 'slider-change', source: 'slider', feature_id: featureId," in record
    assert "trigger, place, before: change.before, after: change.after" in record
    # Undo works on a history slider like on a tile (the same ids)
    assert "syncSlider(change.id, change.before)" in _function_source("undoLastChange")
    # T: the x of a chip is the x it always was
    handler = SRC[SRC.index("document.getElementById('prev-adjustments-body')?.addEventListener('click'"):][:1700]
    assert "logUiEvent('ui-event', { action: 'remove-request', source: 'text' })" in handler
    assert "removeClause(data.removeKey)" in handler and "removeRequestInForce('remove', true)" in handler
    assert "ROUTES.removeTextClause" in _function_source("removeClause") and "ROUTES.clearTextSteering" in _function_source("removeRequestInForce")
    # C: the removal is the existing route; it acts with the next list, as a chip's x or a slider put back to 0
    mark = _function_source("removeEarlierMark")
    assert "ROUTES.removeExampleMark" in mark and "trigger: 'history'" in mark and "marks: exampleMarksPayload(exampleMarks)" in mark
    assert "removedMarks.add(" in mark and "removedMarks.size" in _function_source("pendingChangeCount")
    assert "if (!CLICK_HISTORY_EDITABLE) return false;" in mark
    assert "removedMarks.clear();" in _function_source("fetchAndRender")
    # every Remove is a real button with a name
    assert "aria-label=\"Remove " in _function_source("historyBody")


def test_the_marks_of_a_list_become_earlier_marks_when_the_list_is_updated():
    fetch = _function_source("fetchAndRender")
    assert "clickHistory.push({ round: currentIteration, movie_id: m.movie_id," in fetch and "direction: m.direction" in fetch
    assert fetch.index("clickHistory.push") < fetch.index("renderRecommendations('recs-single'")            # the cards are still there to read the title from
    assert fetch.index("clickHistory.push") < fetch.index("currentIteration = data.iteration")           # and the round is the list the mark was made on


# ---- the element budget of the three controls ---------------------------------------------------------------------------------

class _Control(HTMLParser):
    """The elements of #steering-panel a participant sees, apart from the concept rows (the tiles) of S. Not counted: `hidden`, inline display:none."""

    def __init__(self):
        super().__init__()
        self.stack, self.counted, self.tiles = [], [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.stack.append((tag, a))
        void = tag in ("input", "br", "img", "hr")
        chain = self.stack
        inside = any(x.get("id") == "steering-panel" for _, x in chain)
        hidden = any("hidden" in x or "display:none" in (x.get("style") or "").replace(" ", "") for _, x in chain)
        card = any("slider-card" in (x.get("class") or "").split() for _, x in chain[:-1]) or "slider-card" in (a.get("class") or "").split()
        if inside and not hidden:
            if "slider-card" in (a.get("class") or "").split():
                self.tiles += 1
            elif not card:
                self.counted.append((tag, a.get("id"), a.get("class")))
        if void:
            self.stack.pop()

    def handle_endtag(self, tag):
        while self.stack:
            if self.stack.pop()[0] == tag:
                break


def _control(kind):
    p = _Control()
    p.feed(re.sub(r"<(script|style)\b.*?</\1>", "", _page(kind, raw=True), flags=re.S | re.I))
    return p


@pytest.mark.parametrize("kind,limit", [("S", 22), ("T", 13), ("C", 10)])
def test_the_control_stays_small(kind, limit):
    """S: the search box, the scale and the two columns (the 16 concepts are tiles); T: label, box, Apply and one line
    that says what to write (12 elements before that line, 2026-12-17); C: the same card with a read-only line in the
    place of the box (6 elements before 2026-12-17, when it was one line of counts)."""
    p = _control(kind)
    assert len(p.counted) <= limit, (kind, len(p.counted), p.counted)
    if kind == "S":
        assert p.tiles == 2                                                                         # the test page has two concepts
    ids = [i for _, i, _ in p.counted if i]
    assert len(ids) == len(set(ids))


def test_the_control_budget_would_catch_a_new_element():
    base = len(_control("T").counted)
    html = _page("T", raw=True).replace('<div class="ctl-head">', '<p class="extra">hint</p><div class="ctl-head">', 1)
    p = _Control()
    p.feed(re.sub(r"<(script|style)\b.*?</\1>", "", html, flags=re.S | re.I))
    assert len(p.counted) == base + 1


# ---- accessibility ------------------------------------------------------------------------------------------------------------

def test_the_control_is_reachable_by_keyboard_and_inert_only_while_the_selection_is_open():
    select, steer = _page("S", steer=False), _page("S")
    assert re.search(r'<section[^>]*id="steering-panel"[^>]*\binert\b', select) and not re.search(r'<section[^>]*id="steering-panel"[^>]*\binert\b', steer)
    assert re.search(r'<details[^>]*id="prev-adjustments"[^>]*\binert\b', select) and not re.search(r'<details[^>]*id="prev-adjustments"[^>]*\binert\b', steer)
    assert 'aria-label="Search concepts"' in steer and '<label class="ctl-label" for="text-input">' in _page("T")
    for fid in ("cluster_1", "cluster_2"):                                                          # a range input is keyboard-operable as it is
        assert 'id="slider-%s"' % fid in steer
    assert "aria-valuetext" in _function_source("syncSlider")


def test_no_wording_lives_in_the_stylesheet_for_the_control():
    assert not re.search(r'content: "[A-Za-z]', CONTROLS)
