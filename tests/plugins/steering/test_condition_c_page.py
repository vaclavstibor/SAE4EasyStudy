"""The page of condition C: marks under every poster, separate from the selection; read-only bars drawn by the same
function as T's; undo, reset and the payload carry the marks. Rendered with jinja; the pure JS runs in node."""

import shutil

import pytest

import re

from tests.plugins.steering.test_interface_js_logic import SRC, _node
from tests.plugins.steering.test_study_features import _markup, _render


def _function_source(name):
    """Source of a top-level function of the page, its parameter list skipped (defaults may hold braces)."""
    m = re.search(r"^ {8}(?:async )?function %s\(" % re.escape(name), SRC, re.M)
    assert m, "function %s not found" % name
    i, depth = m.end() - 1, 0
    for i in range(m.end() - 1, len(SRC)):
        depth += {"(": 1, ")": -1}.get(SRC[i], 0)
        if depth == 0:
            break
    i = SRC.index("{", i)
    depth = 0
    for j in range(i, len(SRC)):
        depth += {"{": 1, "}": -1}.get(SRC[j], 0)
        if depth == 0:
            return SRC[m.start(): j + 1]
    raise AssertionError("unbalanced braces in %s" % name)

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _c_page(raw=False):
    html = _render("examples", ["examples", "reset"], block_goal="Something light")
    return html if raw else _markup(html)


def test_the_c_page_has_bars_no_sliders_no_text_box_and_the_shared_bar():
    page = _c_page()
    assert 'id="example-steering"' in page and 'id="example-bars"' in page and 'id="example-marks-count"' in page
    # one instruction per step, written by the frame (the h2, from the page's table); the control holds no sentence of its own
    assert "Press + on movies you want more like and - on movies you want fewer like, then update." in _c_page(raw=True)
    assert "steering-instructions" not in page
    assert 'id="sliders-container"' not in page and 'type="range"' not in page and 'id="text-input"' not in page
    assert 'id="feature-search-input"' not in page
    assert 'id="undo-btn" disabled' in page and 'id="reset-all-btn"' in page and 'id="goal-reminder"' in page
    assert "exampleMode: true" in _c_page(raw=True)
    for other in (_render("sliders", ["sliders", "reset"]), _render("text", ["text", "reset"], text_bridge_mode=True)):
        assert "exampleMode: false" in other and 'id="example-steering"' not in _markup(other)


def test_t_and_c_draw_the_same_bars():
    apply_text = _function_source("applyTextSteering")
    assert "conceptBarsHtml(data.text_bridge_shown" in apply_text and "text-bridge-row" not in apply_text
    assert "conceptBarsHtml(shown" in _function_source("renderExampleBars")


def test_the_marks_are_separate_from_the_selection_and_reach_the_server():
    cards = _function_source("renderRecommendations")
    assert "markBarHtml(movieId, naturalTitle(rec.title || ''))" in cards and 'onclick="toggleLikeFromCard(this)"' in cards
    bar = _function_source("markBarHtml")
    assert "event.stopPropagation(); markFromButton(this, ${dir})" in bar and "onkeydown=\"event.stopPropagation()\"" in bar
    assert "More like this" in bar and "Less like this" in bar
    assert "if (event.target !== card) return;" in _function_source("onRecommendationKeydown")
    fetch = _function_source("fetchAndRender")
    assert "example_marks: exampleMarksPayload(exampleMarks)" in fetch
    assert "renderExampleBars(data.example_shown" in fetch
    assert "kind: 'mark'" in _function_source("setMark") and "ROUTES.exampleMark" in _function_source("setMark")
    assert "change.kind === 'mark'" in _function_source("undoLastChange")
    assert "delete exampleMarks[movieId]" in _function_source("resetAllControls")
    # the marks are the steer step's: disabled (and hidden by the stylesheet) while the selection is open
    assert "'.mark-btn'" in _function_source("applyStep") and "disabled = !steer" in _function_source("applyStep")
    assert "exampleMark:" in SRC


@needs_node
def test_mark_rules_payload_and_count():
    script = "\n".join(_function_source(n) for n in ("markAfterClick", "exampleMarksPayload", "marksCountText")) + """
        console.log(JSON.stringify({
            again: markAfterClick(1, 1), other: markAfterClick(1, -1), fresh: markAfterClick(0, -1),
            payload: exampleMarksPayload({"7": 1, "9": -1, "11": 0}),
            none: marksCountText({}), two: marksCountText({"7": 1, "9": -1, "12": 1}),
        }));"""
    got = _node(script)
    assert (got["again"], got["other"], got["fresh"]) == (0, -1, -1)
    assert got["payload"] == [{"movie_id": 7, "direction": 1}, {"movie_id": 9, "direction": -1}]
    # one line for the marks on the list on screen; the earlier marks are in Previous adjustments, not in this line
    assert got["none"] == "More: 0, Less: 0"
    assert got["two"] == "More: 2, Less: 1"
    assert "marksCountText(exampleMarks)" in _function_source("renderExampleBars")


@needs_node
def test_the_bars_are_signed_and_escaped():
    script = "const LIMITED_NAME_IDS = new Set([]);" + _function_source("escapeText") + _function_source("labelText") + _function_source("labelLineHtml") + _function_source("evidenceMarkHtml") + \
        _function_source("conceptBarsHtml") + """
        console.log(JSON.stringify([conceptBarsHtml([{label: '<b>Noir</b>', coef: -0.5}, {label: 'Space', coef: 1}], 'x'),
                                    conceptBarsHtml([], 'x')]));"""
    html, empty = _node(script)
    assert "&lt;b&gt;Noir&lt;/b&gt;" in html and "<b>" not in html
    assert "name-mark" not in html and "less certain" not in html  # no limited name: no mark, no note
    assert html.index("neg") < html.index("pos") and "width:25%" in html and "width:50%" in html
    assert empty == ""


@needs_node
def test_a_bar_with_a_limited_name_carries_no_mark_and_no_note_line():
    """A bar shows the name only (the author, 2026-12-14: the sign and "This name is less certain." read oddly to a
    participant). A feature outside the study catalogue (evidence "limited") is drawn like any other; its status stays in
    the log (name_status) and on the admin's results page."""
    script = "const LIMITED_NAME_IDS = new Set([]);" + _function_source("escapeText") + _function_source("labelText") + _function_source("labelLineHtml") + _function_source("evidenceMarkHtml") + \
        _function_source("conceptBarsHtml") + """
        const bars = [{label: 'Noir', coef: 1, evidence: 'limited'}, {label: 'Heist', coef: -0.5},
                      {label: 'Feature 77 (no name)', coef: 0.2}, {label: 'Space', coef: 0.1, evidence: 'limited'}];
        console.log(JSON.stringify([conceptBarsHtml(bars, 'x'), conceptBarsHtml(bars.slice(1, 3), 'x')]));"""
    marked, plain = _node(script)
    for html in (marked, plain):
        assert "name-mark" not in html and "evidence-note" not in html and "less certain" not in html and "\u00b0" not in html
    assert "Noir</span>" in marked and "Heist</span>" in marked and "no name)</span>" in marked and "Space</span>" in marked


@needs_node
@pytest.mark.parametrize("mode,mods,extra", [("examples", ["examples", "reset"], {}), ("sliders", ["sliders", "reset"], {}),
                                             ("text", ["text", "reset"], {"text_bridge_mode": True})])
def test_the_rendered_page_scripts_parse(tmp_path, mode, mods, extra):
    import subprocess

    html = _render(mode, mods, **extra)
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
    assert scripts
    for i, script in enumerate(scripts):
        path = tmp_path / ("page_%d.js" % i)
        path.write_text(script, encoding="utf-8")
        result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr[:500]
