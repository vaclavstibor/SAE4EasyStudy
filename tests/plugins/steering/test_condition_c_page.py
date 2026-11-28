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
    # instructions shortened (UI review 2026-11-28); step 1, the same in every condition, says a poster click selects
    assert "“More like this” or “Less like this”" in page and "The bars show what your marks change." in page
    assert "Click a poster to select it" in page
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
    assert "markBarHtml(movieId)" in cards and 'onclick="toggleLikeFromCard(this)"' in cards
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
    # the marks are step 2: locked with the steering panel until the selection is confirmed
    assert ".mark-btn" in _function_source("setSteeringLocked")
    assert "exampleMark:" in SRC


@needs_node
def test_mark_rules_payload_and_count():
    script = "\n".join(_function_source(n) for n in ("markAfterClick", "exampleMarksPayload", "marksCountText")) + """
        console.log(JSON.stringify({
            again: markAfterClick(1, 1), other: markAfterClick(1, -1), fresh: markAfterClick(0, -1),
            payload: exampleMarksPayload({"7": 1, "9": -1, "11": 0}),
            none: marksCountText({}), two: marksCountText({"7": 1, "9": -1, "12": 1}),
            earlier: marksCountText({}, {more: 2, less: 1}),
            both: marksCountText({"7": 1}, {more: 2, less: 1}),
        }));"""
    got = _node(script)
    assert (got["again"], got["other"], got["fresh"]) == (0, -1, -1)
    assert got["payload"] == [{"movie_id": 7, "direction": 1}, {"movie_id": 9, "direction": -1}]
    assert got["none"] == "No marks in this round yet."
    assert got["two"] == "In this round: 2 “more like this”, 1 “less like this”."
    # marks of earlier rounds still act (UI fix 2026-11-28): the line says so instead of "No marks in this round yet."
    assert got["earlier"] == "No new marks in this round. Marks from earlier rounds still act (2 more, 1 less)."
    assert got["both"] == ("In this round: 1 “more like this”, 0 “less like this”. "
                           "Marks from earlier rounds still act (2 more, 1 less).")
    assert "marksCountText(exampleMarks, blockMarks)" in _function_source("renderExampleBars")


@needs_node
def test_the_bars_are_signed_and_escaped():
    script = _function_source("escapeText") + _function_source("conceptBarsHtml") + """
        console.log(JSON.stringify([conceptBarsHtml([{label: '<b>Noir</b>', coef: -0.5}, {label: 'Space', coef: 1}], 'x'),
                                    conceptBarsHtml([], 'x')]));"""
    html, empty = _node(script)
    assert "&lt;b&gt;Noir&lt;/b&gt;" in html and "<b>" not in html
    assert html.index("neg") < html.index("pos") and "width:25%" in html and "width:50%" in html
    assert empty == ""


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
