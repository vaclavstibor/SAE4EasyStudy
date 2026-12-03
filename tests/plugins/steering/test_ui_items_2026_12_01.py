"""UI items of 2026-12-01, torch-free: movies per list in steps of 2, full rows of the list, the request text's
white space, the lock hint and the compact card (source checks, plus the pure functions run in node)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from server.plugins.steering.study_config import list_size_error

ROOT = Path(__file__).resolve().parents[3]
HTML = (ROOT / "server/plugins/steering/templates/steering_interface.html").read_text(encoding="utf-8")
CSS = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
CREATE = (ROOT / "server/plugins/steering/templates/sae_steering_create.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("value", [None, 20, 6, 30, "20", 2])
def test_even_list_sizes_pass(value):
    conf = {} if value is None else {"num_recommendations": value}
    assert list_size_error(conf) is None


@pytest.mark.parametrize("value", [21, 7, 1, 0, -4, "abc", 20.5, True, []])
def test_odd_or_malformed_list_sizes_are_refused_with_a_message(value):
    msg = list_size_error({"num_recommendations": value})
    assert msg and "Movies per list" in msg and "even" in msg


def test_create_form_steps_by_two_and_default_is_unchanged():
    m = re.search(r'<input[^>]*id="num-recommendations"[^>]*>', CREATE)
    assert m and 'value="20"' in m.group(0) and 'step="2"' in m.group(0)


def _fn(name):
    m = re.search(r"^ {8}(?:async )?function %s\(" % re.escape(name), HTML, re.M)
    i = HTML.index(") {", m.end()) + 2
    depth = 0
    for j in range(i, len(HTML)):
        depth += {"{": 1, "}": -1}.get(HTML[j], 0)
        if depth == 0:
            return HTML[m.start() : j + 1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node missing")
def test_grid_columns_make_full_rows_and_follow_the_width():
    """Console (2026-12-02): the list is two rows of ten at every window; the solver gives the poster boxes (it replaces
    gridColumns, which chose 5 or 10 a row). The five study windows: poster width and height from the plan's table."""
    script = "%s\nconsole.log(JSON.stringify(%s));" % (
        _fn("steerLayout"),
        "[[1920, 950], [1536, 730], [1440, 900], [1366, 650], [1280, 600]].map(a => { const r = steerLayout(a[0], a[1]); return [r.pw, r.ph, r.con]; })",
    )
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert out == [[178, 267, 226], [140, 197, 186], [133, 200, 226], [115, 161, 186], [102, 143, 172]]
    assert "grid-template-columns: repeat(10, minmax(0, 1fr))" in CSS


@pytest.mark.skipif(shutil.which("node") is None, reason="node missing")
def test_grid_columns_always_divide_the_number_of_movies():
    """Console (2026-12-02): whatever the window, the solver's boxes are positive and two rows of ten fit the width."""
    script = "%s\nconst bad = [];" % _fn("steerLayout")
    script += "for (let w = 900; w <= 3000; w += 53) for (let h = 480; h <= 1400; h += 37) { const r = steerLayout(w, h);"
    script += " if (r.pw < 40 || r.ph < 60 || r.con < 100 || 10 * r.pw + 9 * r.gap + 2 * r.side > w + 1) bad.push([w, h]); }"
    script += "console.log(JSON.stringify(bad));"
    assert json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout) == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node missing")
def test_request_text_is_normalised_to_single_spaces_on_the_client():
    script = "%s\nconsole.log(JSON.stringify(normaliseRequest('  slow, atmospheric\\r\\nscience   fiction without\\n\\naction\\t ')));" % _fn("normaliseRequest")
    assert json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout) == (
        "slow, atmospheric science fiction without action"
    )


def test_lock_hint_text_and_dimming_rules_exist():
    assert 'id="lock-hint"' in HTML and "Confirm your selection to steer the next list" in HTML
    assert ".steering-panel.awaiting-selection .lock-hint { display: block; }" in CSS
    # console (2026-12-02, B1b): the locked control is not shown; what already acts is (a read-only view, #in-force) next to the lock
    # panel; the dimming rule of the page before is gone
    assert "steering-panel.locked .steering-lock-target > :not(.sk-in-force) { display: none !important; }" in CSS
    assert "opacity: .5; pointer-events: none;" not in CSS[CSS.index("11f the console"):CSS.index("zone A: the steps")]
    assert "setSteeringLocked(locked, locked)" in HTML  # only in the plain "not confirmed yet" state


def test_text_reading_state_wiring():
    assert "Reading your request" in HTML and 'id="text-reading"' in HTML
    body = _fn("applyTextSteering")
    assert "setTextReading(true)" in body and "finally" in body and "setTextReading(false)" in body
    # the payload is the same keys as before
    assert "JSON.stringify({ query, implicit, trigger })" in body


def test_card_is_one_unit_with_genres_and_the_plot_in_the_popover():
    assert "movie-popover" in HTML and "data-overview" in HTML
    section = CSS[CSS.index("/* ---- 11 steering page"): CSS.index("/* ---- 12 questionnaires")]
    assert "attr(data-overview)" not in section  # the plot is not on the card (the poster's ::after is the mark badge only)
    assert re.search(r"\.rec-genres \{[^}]*color: var\(--sk-ov-m\)", CSS)
    assert re.search(r"\.rec-title \{ display: contents; \}", CSS) and ".rec-title .sk-t {" in CSS
