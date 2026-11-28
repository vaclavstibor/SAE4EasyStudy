"""Logic of steering_interface.html, tested without a browser.

Pure functions are cut out of the template source and run in node (skipped when
node is missing); the call structure is checked on the source text.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

TEMPLATE = (
    Path(__file__).resolve().parents[3]
    / "server/plugins/steering/templates/steering_interface.html"
)
SRC = TEMPLATE.read_text(encoding="utf-8")


def _function_source(name):
    """Source of a top-level (8-space indented) function, brace-matched."""
    m = re.search(r"^ {8}(?:async )?function %s\(" % re.escape(name), SRC, re.M)
    assert m, "function %s not found" % name
    i = SRC.index("{", m.end())
    depth = 0
    for j in range(i, len(SRC)):
        depth += {"{": 1, "}": -1}.get(SRC[j], 0)
        if depth == 0:
            return SRC[m.start() : j + 1]
    raise AssertionError("unbalanced braces in %s" % name)


def _node(script):
    out = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True, timeout=30
    )
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@needs_node
def test_a0_commit_sent_snapshot_marks_only_what_was_sent():
    """A-0: a slider moved while the request was in flight stays unsent."""
    script = (
        _function_source("commitSentSnapshot")
        + """
        const sent = {a: 0};
        const live = {a: 0.5, b: 0};
        const snapshot = Object.assign({}, live);   // taken when the payload is built
        live.a = 1.0;                               // moved during the request
        live.c = -1.0;                              // text parsed during the request
        commitSentSnapshot(sent, snapshot);
        // next payload delta is computed against `sent`
        const delta = Object.fromEntries(Object.entries(live)
            .map(([k, v]) => [k, v - (sent[k] || 0)]).filter(([, d]) => Math.abs(d) > 0.001));
        console.log(JSON.stringify({sent, delta}));
        """
    )
    res = _node(script)
    assert res["sent"] == {"a": 0.5, "b": 0}
    assert res["delta"] == {"a": 0.5, "c": -1.0}


def test_a0_fetch_and_render_uses_the_snapshot_not_live_state():
    body = _function_source("fetchAndRender")
    assert "sentSnapshot" in body
    assert "commitSentSnapshot(sentAdjustments, sentSnapshot)" in body
    # the old racy loop over the live state must be gone
    assert not re.search(r"Object\.entries\(featureAdjustments\)\)\s*\{\s*sentAdjustments", body)
    payload = _function_source("buildAdjustmentPayload")
    assert "const sentSnapshot = Object.assign({}, featureAdjustments)" in payload


@needs_node
def test_a19_pending_text_detection():
    script = (
        "let appliedTextQuery = '';"
        + _function_source("pendingTextToApply")
        + """
        console.log(JSON.stringify([
          pendingTextToApply('  more action ', ''),
          pendingTextToApply('more action', 'more action'),
          pendingTextToApply('   ', ''),
          pendingTextToApply(null, ''),
          pendingTextToApply('less gore', 'more action'),
        ]));
        """
    )
    assert _node(script) == ["more action", "", "", "", "less gore"]


def test_a19_get_recommendations_applies_pending_text_first():
    body = _function_source("fetchAndRender")
    apply_at = body.index("applyTextSteering({ implicit: true })")
    # applied before the loading overlay and before the payload is built
    assert apply_at < body.index("loadingOverlay.classList.remove")
    assert apply_at < body.index("buildAdjustmentPayload()")
    assert "pendingTextToApply(" in body
    # a failed or no-match implicit apply stops the fetch instead of dropping the text
    assert re.search(r"if \(!ok\) return;", body)
    # the explicit button must not be flagged implicit (it sends trigger 'button'; Enter sends 'enter')
    assert "applyTextSteering({ trigger: 'button' })" in SRC
    assert "applyTextSteering({ trigger: 'enter' })" in SRC
    assert "body: JSON.stringify({ query, implicit, trigger })" in SRC


def test_a19_server_reads_and_logs_the_implicit_flag():
    root = TEMPLATE.parents[1]
    actions = (root / "routes/steering/actions.py").read_text(encoding="utf-8")
    audit = (root / "service/audit.py").read_text(encoding="utf-8")
    assert 'implicit = data.get("implicit") is True' in actions
    assert "implicit=implicit," in actions
    assert '"implicit": bool(implicit)' in audit


# ---------------------------------------------------------------------------
# Text-only mode: read-only sliders (A-8), replacement (A-18), instructions (A-37)
# ---------------------------------------------------------------------------

_SNAP = (
    "const SLIDER_MAX = 400, SLIDER_CENTER = 200, SLIDER_SCALE = 200;"
    + _function_source("snapAdjustmentValue")
)


@needs_node
def test_a18_second_text_request_replaces_the_first():
    script = (
        _SNAP
        + _function_source("planTextUpdate")
        + """
        const first = planTextUpdate({}, {a: 0.35, b: -0.5});
        // the second request mentions b (new value) and c; a is no longer asked for
        const second = planTextUpdate(first.set, {b: -0.2, c: 0.333});
        // the second request is empty of matches: everything the first set goes back to 0
        const none = planTextUpdate(second.set, {});
        console.log(JSON.stringify({first, second, none}));
        """
    )
    res = _node(script)
    assert res["first"] == {"set": {"a": 0.35, "b": -0.5}, "clear": []}
    assert res["second"]["set"] == {"b": -0.2, "c": 0.35}  # snapped to the 0.05 grid
    assert res["second"]["clear"] == ["a"]
    assert sorted(res["none"]["clear"]) == ["b", "c"] and res["none"]["set"] == {}


def test_a18_apply_text_uses_the_plan_and_resets_it():
    body = SRC[SRC.index("async function applyTextSteering") : SRC.index("async function resetAllControls")]
    assert "planTextUpdate(textSetValues, shownValues)" in body  # shownValues: data.adjustments, or display_adjustments for design A
    assert "data.adjustments" in body and "display_adjustments" in body
    assert "plan.clear.forEach" in body and "textSetValues = Object.assign({}, plan.set)" in body
    assert "textSetValues = {};" in _function_source("resetAllControls")


@needs_node
def test_a8_slider_control_is_disabled_in_text_mode_only():
    script = (
        "const SLIDER_MAX = 400;"
        + _function_source("sliderControlHtml")
        + """
        console.log(JSON.stringify([
          sliderControlHtml('cluster_1', 240, true, 'Dark "noir"'),
          sliderControlHtml('cluster_1', 240, false, 'Dark noir'),
        ]));
        """
    )
    ro, rw = _node(script)
    assert " disabled " in ro + " " and 'aria-readonly="true"' in ro
    assert "disabled" not in rw
    assert 'aria-label="Dark &quot;noir&quot;"' in ro
    assert 'value="240"' in ro


@needs_node
def test_a8_read_only_grid_keeps_concepts_that_still_act():
    script = (
        _function_source("carriedOverFeatures")
        + """
        const shown = [{id: 'a'}, {id: 'b'}];
        const saved = {a: 0.5, x: -0.35, y: 0, z: 0.2};
        const labels = {x: 'Noir', z: 'Space'};
        console.log(JSON.stringify([
          carriedOverFeatures(shown, saved, true, labels, {}),
          carriedOverFeatures(shown, saved, false, labels, {}),
        ]));
        """
    )
    carried, other_modes = _node(script)
    assert [f["id"] for f in carried] == ["x", "z"]  # a is shown, y is 0
    assert carried[0]["label"] == "Noir"
    assert other_modes == []  # sliders and hybrid keep the slider study's behaviour


def test_a8_text_mode_cannot_change_values_by_hand():
    assert "readOnlySliders: {{ 'true' if steering_mode == 'text' else 'false' }}" in SRC
    # no double-click reset, no restore/reset from the history panel
    assert "if (card && !CONFIG.readOnlySliders)" in _function_source("wireFeatureControl")
    assert "if (CONFIG.readOnlySliders)" in _function_source("restoreSliderFromHistory")
    assert "if (CONFIG.readOnlySliders)" in _function_source("resetActivitySlider")
    # the grid is rebuilt in text mode too (it shows what acts)
    assert "CONFIG.steeringMode !== 'text'" not in SRC
    assert "document.getElementById('sliders-container')" in _function_source("fetchAndRender")


def _render(steering_mode, enabled):
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATE.parent)))
    env.globals["url_for"] = lambda endpoint, **kw: "/" + endpoint
    env.globals["csrf_token"] = lambda: "tok"
    return env.get_template("steering_interface.html").render(
        title="Approach A",
        features=[
            {"id": "cluster_1", "label": "Space", "description": "Space movies", "movie_count": 3},
            {"id": "cluster_2", "label": "Noir", "description": "Dark crime", "movie_count": 2},
        ],
        iteration=1, max_iterations=3, steering_mode=steering_mode, enabled_modalities=enabled,
        enable_comparison=False, interaction_mode="cumulative", is_sequential=True,
        current_phase=0, total_phases=2, next_phase_name="", seed_adjustments={},
        has_phase_questionnaire_for_current_phase=True, all_clusters_catalog=[],
        preferences_approved=False, iteration_locked_final=False, num_recommendations=20,
        min_resolution_width=1280, min_resolution_height=720, min_resolution_error="",
        text_steering_composition_mode="replace", text_steering_max_chars=200,
        previous_text_query="", text_suggestions_enabled=True, toggle_default_weight=0.65,
        initial_recs_a=[], initial_recs_b=[], initial_recs=[],
    )


def _markup(html):
    """The page without its <style> and <script> blocks."""
    return re.sub(r"<(style|script)\b.*?</\1>", "", html, flags=re.S | re.I)


def test_a8_a37_text_mode_page_has_read_only_grid_and_matching_instructions():
    html = _markup(_render("text", ["text"]))
    assert html.count("disabled aria-readonly") == 2  # both slider inputs
    assert "Set by your text; rephrase to change." in html
    assert "slider-card slider-readonly" in html
    # A-37: the text-mode instructions; no double-click or search hints, no search box
    assert 'id="steering-instructions-text"' in html
    assert "double-click" not in html.lower()
    assert 'id="feature-search-input"' not in html
    assert "Reset all controls" not in html  # no 'reset' modality configured for T


def test_a37_slider_and_hybrid_pages_keep_their_controls():
    for mode, mods in (("sliders", ["sliders", "reset"]), ("both", ["sliders", "text", "reset"])):
        html = _markup(_render(mode, mods))
        assert "aria-readonly" not in html
        assert "slider-readonly" not in html
        assert 'id="steering-instructions-sliders"' in html
        assert "Double-click it to reset." in html  # instructions shortened (UI review 2026-11-28)
        assert 'id="feature-search-input"' in html


@needs_node
@pytest.mark.parametrize("mode,mods", [("text", ["text"]), ("sliders", ["sliders"]), ("both", ["sliders", "text"])])
def test_rendered_page_script_is_valid_javascript(tmp_path, mode, mods):
    html = _render(mode, mods)
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    assert scripts
    path = tmp_path / "page.js"
    path.write_text("\n;\n".join(scripts), encoding="utf-8")
    subprocess.run(["node", "--check", str(path)], check=True, capture_output=True, timeout=30)
