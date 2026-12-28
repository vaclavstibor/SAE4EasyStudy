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
    # applied before the main button says "Updating..." and before the payload is built
    assert apply_at < body.index("updating = true")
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
        + _function_source("labelText")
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
    # no double-click reset (the page has no history panel of its own any more)
    assert "if (card && !CONFIG.readOnlySliders)" in _function_source("wireFeatureControl")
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
    # A-37: the page says T in its frame (the one instruction is the h2, not a paragraph of the control); no search box
    assert 'data-kind="T"' in html and "steering-instructions" not in html
    assert "double-click" not in html.lower()
    assert 'id="feature-search-input"' not in html
    assert "Reset all controls" not in html  # no 'reset' modality configured for T


def test_a37_slider_and_hybrid_pages_keep_their_controls():
    for mode, mods in (("sliders", ["sliders", "reset"]), ("both", ["sliders", "text", "reset"])):
        html = _markup(_render(mode, mods))
        assert "aria-readonly" not in html
        assert "slider-readonly" not in html
        assert 'data-kind="S"' in html and "steering-instructions" not in html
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


# ---------------------------------------------------------------------------
# The text box after an undo or a removed request: it shows the request in force, so the main button sends nothing again
# ---------------------------------------------------------------------------

_BOX_PAGE = """
const boxes = {};
function box(id) {
  return boxes[id] = boxes[id] || { id, value: '', innerHTML: '', textContent: '', style: {}, children: [], disabled: false,
    classList: { add() {}, remove() {}, toggle() {} }, setAttribute() {}, dispatchEvent(e) { this.events = (this.events || 0) + 1; } };
}
const document = { getElementById: box, body: { classList: { add() {}, remove() {} } } };
class MutationObserver { observe() {} }
class Event { constructor(type) { this.type = type; } }
const window = {}, CONFIG = {}, JSON_CSRF_HEADERS = {}, TEXT_STEERING_MAX_CHARS = 200, TEXT_SUGGESTIONS_ENABLED = false;
const ROUTES = { parseTextSteering: 'parse', clearTextSteering: 'clear', removeTextClause: 'remove' };
const featureAdjustments = {}, sliderCommitted = {}, likedMovies = {}, exampleMarks = {}, controlHistory = [];
const removedSinceList = new Set();
let busy = false, updating = false, textReading = false;
const none = () => {};
const logUiEvent = none, renderMainButton = none, renderControlState = none, renderRequestsInForce = none, applyStep = none;
const refreshUndoButton = none, showToast = none, syncSlider = none, setMark = none;
const reqBarsHtml = () => '', conceptBarsHtml = () => '', labelText = x => x, exampleMarksPayload = () => [];
const refreshResolutionGate = () => true, canRequestList = () => true, collectSearchContext = () => ({});
const buildAdjustmentPayload = () => ({}), pushControlChange = c => { if (c) controlHistory.push(c); };
console.error = none;

// the server: the clauses of a request are its parts between commas; "xyz" is read as nothing (service/text_requests.py)
const server = { active: ACTIVE, text: '', draft: [] };
const entry = q => ({ key: q, query: q, phrase: q, sign: 1, count: 1 });
const state = () => ({ active: server.active.map(entry), acting: server.active.concat(server.draft).map(entry),
                       draft_text: server.text, shown: [] });
const sent = [];
let requestInForce = '', reqState = state();
async function fetch(url, options) {
  const body = JSON.parse(options.body);
  if (!(url in { parse: 1, clear: 1, remove: 1 })) { sent.push(['list']); return { ok: false, status: 503 }; }   // the test ends here
  sent.push([url, body.query || body.key || '', body.trigger]);
  if (url === 'parse' && body.query === 'xyz') return { ok: true, json: async () => ({ status: 'no-match' }) };
  if (url === 'parse') { server.text = body.query; server.draft = body.query.split(', '); }
  if (url === 'clear') { server.text = ''; server.draft = []; }
  if (url === 'remove') {
    server.active = server.active.filter(q => q !== body.key);
    server.draft = server.draft.filter(q => q !== body.key);
    if (!server.draft.length) server.text = '';
  }
  return { ok: true, json: async () => ({ status: 'ok', adjustments: {}, requests: state() }) };
}
const input = box('text-input');
const type = text => { input.value = text; };
const apply = async text => { type(text); return applyTextSteering({ trigger: 'button' }); };
// what the box shows, the request in force, and what the main button sends then
async function look() {
  const from = sent.length, shown = input.value;
  await fetchAndRender();
  return { box: shown, inForce: requestInForce, sent: sent.slice(from) };
}
"""


def _in_session_order():
    """The list request leaves the page through inSessionOrder (2026-12-28), so a stub page has the helper too."""
    return ("const SESSION_WRITE_WAIT_MS = 50; let sessionWrites = Promise.resolve();\n"
            + _function_source("inSessionOrder") + "\n")


_IN_SESSION_ORDER = _in_session_order()


def _box_after(steps, accumulates=True, active=()):
    """Run ``steps`` on the page's own functions (from the removed chip to the reset) with a stub page and server."""
    code = SRC[SRC.index("        async function removeClause(key)") : SRC.index("        async function resetAllControls(")]
    return _node(
        _BOX_PAGE.replace("ACTIVE", json.dumps(list(active)))
        + "const TEXT_ACCUMULATES = %s;" % ("true" if accumulates else "false")
        + _IN_SESSION_ORDER
        + "".join(_function_source(f) for f in ("textChange", "snapAdjustmentValue", "planTextUpdate", "fetchAndRender"))
        + code
        + "(async () => { %s\n console.log(JSON.stringify(await look())); })();" % steps
    )


both_text_modes = pytest.mark.parametrize("accumulates", [True, False], ids=["requests-add-up", "one-request"])
NOTHING_BUT_THE_LIST = [["list"]]


@needs_node
@both_text_modes
def test_undo_of_an_apply_puts_the_earlier_request_in_the_box(accumulates):
    res = _box_after("await apply('more action'); await apply('less gore'); await undoLastChange();", accumulates)
    assert res == {"box": "more action", "inForce": "more action", "sent": NOTHING_BUT_THE_LIST}


@needs_node
@both_text_modes
def test_undo_of_the_first_apply_empties_the_box(accumulates):
    res = _box_after("await apply('more action'); await undoLastChange();", accumulates)
    assert res == {"box": "", "inForce": "", "sent": NOTHING_BUT_THE_LIST}


@needs_node
@both_text_modes
def test_steps_back_through_several_requests_keep_the_box_with_the_request_in_force(accumulates):
    """The page has no other step back through requests than Undo pressed again."""
    applied = "await apply('one'); await apply('two'); await apply('three'); await undoLastChange(); await undoLastChange();"
    assert _box_after(applied, accumulates) == {"box": "one", "inForce": "one", "sent": NOTHING_BUT_THE_LIST}
    res = _box_after(applied + "await undoLastChange();", accumulates)
    assert res == {"box": "", "inForce": "", "sent": NOTHING_BUT_THE_LIST}


@needs_node
def test_a_removed_chip_empties_the_box():
    res = _box_after("await apply('more action'); await removeClause('more action');")
    assert res == {"box": "", "inForce": "", "sent": NOTHING_BUT_THE_LIST}
    # the other text modes: the x on the one request in force
    res = _box_after("await apply('more action'); await removeRequestInForce('remove', true);", accumulates=False)
    assert res == {"box": "", "inForce": "", "sent": NOTHING_BUT_THE_LIST}


@needs_node
def test_a_removed_chip_leaves_the_request_that_still_acts_in_the_box():
    # an earlier list's clause goes, this round's request stays; one clause of this round's request goes: the server keeps its text
    for key in ("older", "less gore"):
        res = _box_after("await apply('more action, less gore'); await removeClause('%s');" % key, active=["older"])
        assert res == {"box": "more action, less gore", "inForce": "more action, less gore", "sent": NOTHING_BUT_THE_LIST}


@needs_node
def test_text_that_found_nothing_is_not_sent_again_after_an_undo_or_a_removal():
    for change in ("undoLastChange()", "removeClause('more action')"):
        res = _box_after("await apply('more action'); await apply('xyz'); await %s;" % change)
        assert res == {"box": "", "inForce": "", "sent": NOTHING_BUT_THE_LIST}


@needs_node
def test_typed_text_never_applied_survives_an_undo_and_a_removal():
    """New text is the participant's next request: the undo or the removal neither drops nor sends it."""
    for change, call in (("undoLastChange()", ["clear", "", "undo"]), ("removeClause('more action')", ["remove", "more action", "remove"])):
        res = _box_after(
            "await apply('more action'); type('witty comedies'); await %s;"
            " if (JSON.stringify(sent.slice(1)) !== '%s') throw new Error(JSON.stringify(sent));" % (change, json.dumps([call], separators=(",", ":")))
        )
        assert res["box"] == "witty comedies"
        # the main button applies typed text, as it does without an undo
        assert res["sent"] == [["parse", "witty comedies", "get-recommendations"], ["list"]]


def test_every_undo_and_removal_of_a_request_goes_through_the_box():
    assert "followRequestInForce(reqState.draft_text || '')" in _function_source("removeClause")
    assert "followRequestInForce('')" in _function_source("removeRequestInForce")
    apply_text = SRC[SRC.index("async function applyTextSteering(") : SRC.index("async function resetAllControls(")]
    assert apply_text.count("followRequestInForce(") == 1
    # before the applied text moves on: it tells typed text from the text applied last
    assert apply_text.index("if (trigger === 'undo') followRequestInForce(query);") < apply_text.index("appliedTextQuery = query;\n                if (record)")


# "Reset all controls" (the same fault, found by the review of 2026-12-27): the box is a control and goes back to empty


def _box_after_reset(steps):
    """As ``_box_after``, with the page's reset function and the few names it needs on top."""
    code = SRC[SRC.index("        async function removeClause(key)") : SRC.index("        function buildAdjustmentPayload(")]
    return _node(
        _BOX_PAGE.replace("ACTIVE", "[]")
        + "const TEXT_ACCUMULATES = true, SELECTION_LEGACY = false;"
        + "let resetPending = false, listTextQuery = '', clickHistory = [], listRequestsKey = '';"
        + "const sentAdjustments = {}, removedMarks = new Set();"
        + "const movedConceptIds = () => [], syncMarkUI = none, renderPrevAdjustments = none, returnTilesToGrid = none;"
        + _IN_SESSION_ORDER
        + "".join(_function_source(f) for f in ("textChange", "snapAdjustmentValue", "planTextUpdate", "fetchAndRender"))
        + code
        + "(async () => { %s\n console.log(JSON.stringify(Object.assign(await look(), { told: input.events || 0 }))); })();" % steps
    )


@needs_node
def test_a_reset_empties_the_box_so_the_main_button_sends_no_old_request():
    res = _box_after_reset("await apply('more action'); input.events = 0; await resetAllControls();")
    assert res == {"box": "", "inForce": "", "sent": NOTHING_BUT_THE_LIST, "told": 1}


@needs_node
def test_a_reset_also_drops_text_that_was_typed_and_not_applied():
    res = _box_after_reset("await apply('more action'); type('witty comedies'); await resetAllControls();")
    assert res["box"] == "" and res["inForce"] == "" and res["sent"] == NOTHING_BUT_THE_LIST


def test_the_reset_and_the_undo_tell_the_page_that_the_box_changed():
    reset = _function_source("resetAllControls")
    assert "requestBox.value = ''" in reset and "requestBox.dispatchEvent(new Event('input'))" in reset
    # the counter, the "nothing found" line and the status line listen to this event
    assert "input.dispatchEvent(new Event('input'))" in _function_source("followRequestInForce")


# ---- 2026-12-28: session-writing requests of one page leave it one after another ----------------------------------
# Rehearsal on the server: a movie click still being saved when Continue was pressed wrote its older copy of the
# session back and wiped the confirmation; the next list was refused and the page had no way on (two of six scripted
# participants). In the page the click log, Continue, the example marks and the list request now wait for each other.


@needs_node
def test_session_writes_leave_the_page_one_after_another():
    """A slow first request (the click) ends before the second (Continue) starts; a failed one blocks nothing."""
    script = (
        "const SESSION_WRITE_WAIT_MS = 2000; let sessionWrites = Promise.resolve();\n"
        + _function_source("inSessionOrder")
        + """
        const log = [];
        const request = (name, ms, fail) => () => new Promise((resolve, reject) => {
            log.push('start ' + name);
            setTimeout(() => { log.push('end ' + name); fail ? reject(new Error(name)) : resolve(name); }, ms);
        });
        const click = inSessionOrder(request('click', 60));
        const broken = inSessionOrder(request('broken', 5, true));
        const approve = inSessionOrder(request('approve', 1));
        Promise.allSettled([click, broken, approve]).then(results => {
            console.log(JSON.stringify({log, results: results.map(r => r.status + ':' + (r.value || r.reason.message))}));
        });
        """
    )
    out = _node(script)
    assert out["log"] == ["start click", "end click", "start broken", "end broken", "start approve", "end approve"]
    # each caller gets its own result: the failure reaches the request that failed and no other
    assert out["results"] == ["fulfilled:click", "rejected:broken", "fulfilled:approve"]


@needs_node
def test_a_request_that_hangs_holds_the_next_one_only_for_the_set_time():
    """A click whose answer never comes: the next request is sent after the wait, not never, and the requests
    behind it keep their order (each waits for the one before it, counted from when that one was sent)."""
    script = (
        "const SESSION_WRITE_WAIT_MS = 120; let sessionWrites = Promise.resolve();\n"
        + _function_source("inSessionOrder")
        + """
        const t0 = Date.now(), log = [];
        const request = (name, ms) => () => new Promise(resolve => {
            log.push('start ' + name);
            setTimeout(() => { log.push('end ' + name); resolve(Date.now() - t0); }, ms);
        });
        inSessionOrder(() => new Promise(() => {}));              // never answered
        const second = inSessionOrder(request('click', 60));
        const third = inSessionOrder(request('approve', 1));
        Promise.all([second, third]).then(() => console.log(JSON.stringify({log, sentAfter: Date.now() - t0})));
        """
    )
    out = _node(script)
    assert out["log"] == ["start click", "end click", "start approve", "end approve"]
    assert 150 <= out["sentAfter"] < 1500
    assert "const SESSION_WRITE_WAIT_MS = 20000;" in SRC


@needs_node
def test_a_queue_longer_than_the_wait_keeps_its_order():
    """Six slow clicks, together longer than the wait, then Continue: Continue starts after the last click ended."""
    script = (
        "const SESSION_WRITE_WAIT_MS = 100; let sessionWrites = Promise.resolve();\n"
        + _function_source("inSessionOrder")
        + """
        const log = [];
        const request = (name, ms) => () => new Promise(resolve => {
            log.push('start ' + name);
            setTimeout(() => { log.push('end ' + name); resolve(); }, ms);
        });
        for (let i = 1; i <= 6; i++) inSessionOrder(request('click' + i, 40));
        inSessionOrder(request('approve', 1)).then(() => console.log(JSON.stringify({log})));
        """
    )
    log = _node(script)["log"]
    expected = [w + " click%d" % i for i in range(1, 7) for w in ("start", "end")] + ["start approve", "end approve"]
    assert log == expected


def test_the_requests_that_write_the_session_are_sent_in_order():
    """The click log, Continue, both example-mark requests and the list request go through inSessionOrder."""
    for target in (
        """fetch('{{ url_for("sae_steering.log_movie_feedback") }}'""",
        "fetch(ROUTES.approvePreferences",
        "fetch(ROUTES.exampleMark",
        "fetch(ROUTES.removeExampleMark",
        """fetch('{{ url_for("sae_steering.adjust_features") }}'""",
    ):
        assert SRC.count(target) == 1, target
        assert "inSessionOrder(() => " + target in SRC, target


def test_a_list_refused_for_a_missing_confirmation_opens_the_select_step_again():
    """The server names the refusal; the page then shows Continue again instead of leaving no way on."""
    code = "selection_not_confirmed"
    controller = (TEMPLATE.parents[1] / "service/iteration_controller.py").read_text(encoding="utf-8")
    refusal = controller[controller.index("def preference_confirmation_error"):]
    assert '"code": "%s"' % code in refusal[: refusal.index("\n\n\n")]
    branch = SRC[SRC.index("const unconfirmed = data.code === '%s';" % code):]
    branch = branch[: branch.index("} catch (error)")]
    # the select step opens again only when the server is on the list this page shows; else the page asks for a reload
    assert "const olderList = unconfirmed && Number(data.iteration) !== currentIteration;" in branch
    opened = branch[branch.index("if (unconfirmed && !olderList) {"):]
    assert "preferencesApproved = false;" in opened and "applyStep();" in opened[: opened.index("}")]
    older = branch[branch.index("if (olderList) {"):]
    assert "showToast('This page shows an older list. Please reload the page.');" in older[: older.index("} else {")]
    assert SRC.count("This page shows an older list. Please reload the page.") == 2   # the sentence a stale click shows
    assert '"iteration": int(session.get("iteration", 1) or 1)}' in controller
