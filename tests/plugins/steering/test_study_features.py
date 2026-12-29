"""Features that help the studies, the same in both conditions (app session 2026-11-19, step 4).

Both conditions: undo the last change of the round, reset, a busy guard against double submits, the goal reminder.
Text: the request in force with a remove (x), "nothing found" changes nothing, Enter applies, one static example.
T with the text bridge shows no slider grid (preregistration section 3: no slider values are shown).

Runs without torch:  python -m pytest --noconftest tests/plugins/steering/test_study_features.py
"""

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.modalities.base import SteeringResult  # noqa: E402
from server.plugins.steering.service import participation as part  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.test_interface_js_logic import SRC, _function_source, _markup  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_DIR = ROOT / "server/plugins/steering/templates"


def _render(steering_mode, enabled, **extra):
    jinja2 = pytest.importorskip("jinja2")
    # autoescape as Flask's render_template does for .html
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)), autoescape=True)
    env.globals["url_for"] = lambda endpoint, **kw: "/" + endpoint
    env.globals["csrf_token"] = lambda: "tok"
    params = dict(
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
        previous_text_query="", text_suggestions_enabled=False, toggle_default_weight=0.65,
        initial_recs_a=[], initial_recs_b=[], initial_recs=[],
    )
    params.update(extra)
    return env.get_template("steering_interface.html").render(**params)


def _study_pages(goal="A light comedy for Friday"):
    s = _markup(_render("sliders", ["sliders", "reset"], block_goal=goal))
    t = _markup(_render("text", ["text", "reset"], block_goal=goal, text_bridge_mode=True))
    return s, t


# ---- the pages: the same bar and reminder in both, only the control differs -----------------------


def test_both_conditions_have_undo_reset_and_the_same_goal_reminder():
    for page in _study_pages():
        assert 'id="undo-btn" disabled' in page  # nothing to undo yet
        assert 'id="reset-all-btn"' in page
        assert 'id="goal-reminder"' in page and "Your goal: <em>A light comedy for Friday</em>" in page
        assert 'id="apply-btn"' in page


def test_the_goal_is_escaped():
    s, _ = _study_pages(goal="<b>x</b>")
    assert "<b>x</b>" not in s and "&lt;b&gt;x&lt;/b&gt;" in s


def test_text_bridge_page_shows_no_slider_grid_and_says_bars():
    _, t = _study_pages()
    assert 'id="sliders-container"' not in t and 'type="range"' not in t
    assert "Set by your text" not in t and "The sliders show" not in t
    assert 'data-kind="T"' in t and "steering-instructions" not in t  # the one instruction is the frame's (its T sentence is in the script)
    # one box, its label and Apply; no example request, no hint line, no counter before the first character
    assert 'id="text-input"' in t and 'for="text-input">Your request</label>' in t and ">Apply</button>" in t
    for gone in ("Examples:", "less violence", "Press Enter to apply", "Not sure what to write", "text-steering-example", "Apply Text Preferences"):
        assert gone not in t, gone
    assert 'id="text-suggestions"' not in t  # personalised chips are off when the config says so


def test_slider_page_has_no_text_box_and_keeps_search():
    s, _ = _study_pages()
    assert 'id="text-input"' not in s and 'id="feature-search-input"' in s
    assert 'id="sliders-container"' in s


def test_the_request_in_force_is_a_chip_with_a_remove_button_in_previous_adjustments():
    """The chip is written by the script into the one history slot (the same slot in S, T and C); the markup has the slot, empty."""
    t = _markup(_render("text", ["text", "reset"], text_bridge_mode=True, previous_text_query="dark thrillers"))
    assert 'id="prev-adjustments-body"' in t and 'id="text-requests"' not in t
    raw = _render("text", ["text", "reset"], text_bridge_mode=True, previous_text_query="dark thrillers")
    assert 'let requestInForce = "dark thrillers"' in raw and "requestChips()" in _function_source("renderPrevAdjustments")
    chips = _function_source("requestChips")
    assert "data-remove-request=\"1\"" in chips and "Remove this request" in chips


def test_legacy_text_methods_keep_their_read_only_grid():
    page = _markup(_render("text", ["text"]))
    assert 'id="sliders-container"' in page and "Set by your text; rephrase to change." in page


# ---- the pure JS parts (node) -------------------------------------------------------------------

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _node(script):
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30)
    return json.loads(out.stdout)


@needs_node
def test_slider_and_text_changes_for_undo():
    script = _function_source("sliderChange") + _function_source("textChange") + """
    const committed = {};
    const out = [];
    out.push(sliderChange(committed, 'c1', 0.4));   // 0 -> 0.4
    out.push(sliderChange(committed, 'c1', 0.4));   // no change
    out.push(sliderChange(committed, 'c1', -0.2));  // 0.4 -> -0.2
    out.push(textChange('', 'more space'));
    out.push(textChange('more space', 'more space'));
    out.push(textChange('more space', ''));
    console.log(JSON.stringify(out));
    """
    got = _node(script)
    assert got[0] == {"kind": "slider", "id": "c1", "before": 0, "after": 0.4}
    assert got[1] is None
    assert got[2] == {"kind": "slider", "id": "c1", "before": 0.4, "after": -0.2}
    assert got[3] == {"kind": "text", "before": "", "after": "more space"}
    assert got[4] is None
    assert got[5] == {"kind": "text", "before": "more space", "after": ""}


@needs_node
def test_run_busy_blocks_a_second_submit_while_the_first_runs():
    script = "let busy = false; const document = {body: {classList: {add(){}, remove(){}}}};" + _function_source(
        "runBusy"
    ) + """
    let calls = 0;
    const slow = () => new Promise(r => setTimeout(() => { calls += 1; r(true); }, 20));
    Promise.all([runBusy(slow), runBusy(slow), runBusy(slow)]).then(res => {
        runBusy(slow).then(last => console.log(JSON.stringify({res, calls, last})));
    });
    """
    got = _node(script)
    assert got == {"res": [True, False, False], "calls": 2, "last": True}


def test_wiring_undo_enter_remove_and_the_busy_guard():
    # 2026-12-29: the click goes through pressUpdate, which asks once when nothing was changed and else runs the same
    assert "getElementById('apply-btn').addEventListener('click', pressUpdate)" in SRC
    assert "runBusy(fetchAndRender);" in SRC[SRC.index("function pressUpdate()"):][:700]
    assert "addEventListener('click', () => runBusy(undoLastChange))" in SRC
    assert "event.key === 'Enter' && !event.isComposing" in SRC     # the box is one line since 2026-12-17
    assert "removeRequestInForce('remove', true)" in SRC
    body = _function_source("fetchAndRender")
    assert "controlHistory.length = 0" in body  # undo works within a round
    undo = _function_source("undoLastChange")
    assert "applyTextSteering({ query: change.before, trigger: 'undo', record: false })" in undo
    assert "removeRequestInForce('undo', false)" in undo
    # (its default argument "options = {}" defeats the brace matcher: cut it out by its neighbours)
    apply = SRC[SRC.index("async function applyTextSteering("):SRC.index("async function resetAllControls(")]
    assert apply.index("data.status === 'no-match'") < apply.index("planTextUpdate(")  # nothing changes on no-match


# ---- the server -----------------------------------------------------------------------------------

SETTINGS = {
    "dataset": "ml-32m-filtered",
    "models": [
        {"id": "s", "name": "S", "base": "elsa", "sae": "TopKSAE-1024", "enabled_modalities": ["sliders", "reset"]},
        {"id": "t", "name": "T", "base": "elsa", "sae": "TopKSAE-1024", "enabled_modalities": ["text", "reset"]},
    ],
    "comparison_mode": "sequential",
    "enable_comparison": True,
    "randomize_approach_order": False,
}


class _FakeText:
    def apply(self, data, conf=None, active_model=None):
        query = data.get("query", "")
        clauses = [w for w in query.split() if w not in ("please", "les")]
        meta = {"matched": len(clauses), "segments": [], "text_bridge_shown": [], "display_only": True,
                "display_adjustments": {}}
        return SteeringResult(features=[], adjustments={}, metadata=meta)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    app = make_app(tmp_path, settings=SETTINGS)
    from server.plugins.steering.plugin import bp as steering_bp
    from server.plugins.steering.routes.steering import actions

    monkeypatch.setattr(actions, "get_modality_strategy", lambda name: _FakeText())
    app.register_blueprint(steering_bp)
    with app.app_context():
        pid = add_participation("u-feat")
        yield app, pid
        db.session.remove()


def _client(app, pid):
    client = app.test_client()
    with client.session_transaction() as s:
        s.update({"participation_id": pid, "user_study_id": 1, "user_study_guid": "g1", "current_phase": 1,
                  "approach_order": [0, 1], "approach_order_logged": True, "iteration": 1})
    return client


def _post(client, url, body):
    return client.post(url, data=json.dumps(body), content_type="application/json")


def test_nothing_found_changes_nothing_and_says_so(env):
    app, pid = env
    client = _client(app, pid)
    r = _post(client, "/sae_steering/parse-text-steering", {"query": "dark thrillers", "trigger": "enter"})
    assert r.get_json()["status"] == "ok"
    r = _post(client, "/sae_steering/parse-text-steering", {"query": "les", "trigger": "button"}).get_json()
    assert r["status"] == "no-match" and "Nothing found for “les”, so nothing changed." in r["message"]
    with client.session_transaction() as s:
        assert s["last_text_steering"]["query"] == "dark thrillers"  # still in force
    events = StudyEvent.query.filter_by(participation_id=pid, type="text-steering-parsed").order_by(StudyEvent.seq).all()
    assert [(e.payload["trigger"], e.payload["changed"]) for e in events] == [("enter", True), ("button", False)]


def test_removing_the_request_in_force_is_logged_as_a_text_request_reset(env):
    app, pid = env
    client = _client(app, pid)
    _post(client, "/sae_steering/parse-text-steering", {"query": "dark thrillers"})
    r = _post(client, "/sae_steering/clear-text-steering", {"trigger": "remove"})
    assert r.get_json() == {"status": "ok", "trigger": "remove"}
    with client.session_transaction() as s:
        assert s["last_text_steering"] == {}
    (event,) = StudyEvent.query.filter_by(participation_id=pid, type="global-reset").all()
    assert event.payload["scope"] == "text-request" and event.payload["trigger"] == "remove"
    # an unknown trigger is stored as 'remove'
    assert _post(client, "/sae_steering/clear-text-steering", {"trigger": "x"}).get_json()["trigger"] == "remove"


def test_an_unknown_trigger_is_stored_as_button(env):
    app, pid = env
    client = _client(app, pid)
    _post(client, "/sae_steering/parse-text-steering", {"query": "space", "trigger": "<script>"})
    (event,) = StudyEvent.query.filter_by(participation_id=pid, type="text-steering-parsed").all()
    assert event.payload["trigger"] == "button"


def test_the_study_config_gives_both_conditions_reset_and_turns_the_chips_off():
    raw = json.loads((ROOT / "qa/configs/study_s_vs_t.json").read_text(encoding="utf-8"))
    s, t = raw["models"]
    assert "reset" in s["enabled_modalities"] and "reset" in t["enabled_modalities"]
    assert t["text_suggestions"] is False
    assert t["text_bridge"]["conditional_pool"] is False
