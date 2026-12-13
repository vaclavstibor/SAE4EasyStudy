"""A study without a goal step (require_goal false; author, 2026-12-13): nothing a participant sees names or needs a goal.

The goal page is skipped, the block questionnaire drops the goal reminder and item G1 (one questionnaire file with a
conditional part), the recall aid of the final page shows no goal, the steering page shows no goal line, and the
completeness check and the study monitor do not wait for a goal. With require_goal true everything is as before.
Torch-free (the heavy ``imdb`` import is stubbed if missing).
"""

import json
import re
import shutil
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

from server.platform.participant_flow.routes import fill_questionnaire_context  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import completeness, goals, recall, study_monitor  # noqa: E402
from server.plugins.steering.service import participation as part  # noqa: E402
from server.plugins.steering.study_config import normalize_study_config  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.test_study_features import _markup, _render  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "server"
BLOCK_Q = "sae_interface_study_block_questionnaire.html"
FINAL_Q = "sae_interface_study_final_questionnaire_ranks.html"
BLOCK_FILE = (ROOT / "static/questionnairs" / BLOCK_Q).read_text(encoding="utf-8")
CONFIGS = REPO / "qa/configs"
SETTINGS = {
    "dataset": "ml-32m-filtered",
    "models": [
        {"id": "s", "name": "Sliders and search", "base": "elsa", "sae": "TopKSAE-1024",
         "enabled_modalities": ["sliders", "reset"], "phase_questionnaire_file": BLOCK_Q},
        {"id": "t", "name": "Text only", "base": "elsa", "sae": "TopKSAE-1024",
         "enabled_modalities": ["text"], "phase_questionnaire_file": BLOCK_Q},
    ],
    "comparison_mode": "sequential", "randomize_approach_order": True, "require_goal": False, "goal_scope": "study",
    "selection_scope": "every_list", "num_iterations": 3, "questionnaire_file": FINAL_Q,
}
def _visible(html):
    return re.sub(r"<!--.*?-->", "", html, flags=re.S)  # the file's own comment names the tokens; it is not on the page


GOAL_WORDS = ("goal I stated", "g1_goal_met", 'id="goal-reminder"', "Your goal", "no goal was stated")


# ---- the configurations ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["study_s_t_c_feature.json", "study_s_t_c_feature_224.json"])
def test_the_three_approach_configurations_ask_for_no_goal(name):
    raw = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
    assert raw["require_goal"] is False and goals.goal_required(normalize_study_config(raw)) is False
    assert "goal" not in raw["text_overrides"]["study_intro"].lower()  # the introduction does not announce a goal step


@pytest.mark.parametrize("name", ["study_s_t_c.json", "study_s_vs_t.json", "study_s_t_c_legacy_ui.json"])
def test_the_other_configurations_keep_their_goal(name):
    raw = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
    assert raw.get("require_goal") is True


# ---- the block questionnaire: one file, one condition ----------------------------------------------------------------------

def test_the_block_questionnaire_drops_the_goal_reminder_and_g1_without_a_goal():
    ctx = {"APPROACH": "Approach A", "GOAL": "robots", "GOAL_LABEL": "Your goal"}
    asked = fill_questionnaire_context(BLOCK_FILE, dict(ctx, GOAL_ASKED=True))
    assert 'name="g1_goal_met"' in asked and "The final list met the goal I stated." in asked and "robots" in asked
    assert fill_questionnaire_context(BLOCK_FILE, ctx) == asked  # no GOAL_ASKED in the context: shown, as before
    none = _visible(fill_questionnaire_context(BLOCK_FILE, dict(ctx, GOAL_ASKED=False)))
    for word in GOAL_WORDS[:3] + ("robots", "%%"):
        assert word not in none, word
    # everything else is still asked
    for field in ("p1a_accuracy", "p1c_diversity", "p2a_control", "p5a_satisfaction", "e1_easy_to_use", "x1_concepts_clear",
                  "p_attention_check"):
        assert 'name="%s" value="1" required' % field in none, field
    assert none.count('name="g1_goal_met"') == 0 and asked.count('name="g1_goal_met"') == 7


def test_a_conditional_part_does_not_touch_other_questionnaires():
    text = "<p>a</p>%%WHEN X%%<p>b</p>%%END X%%<p>c %%Y%%</p>"
    assert fill_questionnaire_context(text, {"X": False, "Y": "y"}) == "<p>a</p><p>c y</p>"
    assert fill_questionnaire_context(text, {"X": True, "Y": "y"}) == "<p>a</p><p>b</p><p>c y</p>"
    assert fill_questionnaire_context(text, None) == "<p>a</p><p>b</p><p>c </p>"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    app = make_app(tmp_path, settings=SETTINGS)
    from server.platform.participant_flow import routes as flow_routes
    from server.platform.shared import questionnaire_cache
    from server.plugins.steering.plugin import bp as steering_bp

    root = tmp_path / "root"
    shutil.copytree(ROOT / "static" / "questionnairs", root / "static" / "questionnairs")
    monkeypatch.setattr(questionnaire_cache, "get_abs_project_root_path", lambda: root)
    monkeypatch.setattr(flow_routes, "get_abs_project_root_path", lambda: root)
    app.jinja_env.globals["csrf_token"] = lambda: "tok"
    app.register_blueprint(steering_bp)
    app.register_blueprint(flow_routes.bp)
    with app.app_context():
        pid = add_participation("u-nogoal")
        order, labels = part.assign_counterbalanced(db.session.get(Participation, pid), 2)
        yield app, pid, order, labels
        db.session.remove()


def _login(client, pid, order, labels, phase=0, iteration=1):
    with client.session_transaction() as s:
        s.update(participation_id=pid, user_study_id=1, user_study_guid="g1", approach_order=order, approach_labels=labels,
                 approach_order_logged=True, current_phase=phase, iteration=iteration)


def test_the_goal_page_is_skipped_and_the_block_questionnaire_page_shows_no_goal(env):
    app, pid, order, labels = env
    from server.plugins.steering.routes import study

    client = app.test_client()
    _login(client, pid, order, labels)
    assert study.goal_needed_before_steering(normalize_study_config(SETTINGS)) is False
    assert client.get("/sae_steering/goal").headers["Location"].endswith("/sae_steering/steering")
    with app.test_request_context("/"):
        from flask import session

        session.update(participation_id=pid, approach_order=order, approach_labels=labels, approach_order_logged=True,
                       current_phase=0)
        study._set_approach_questionnaire_context(normalize_study_config(SETTINGS), 0)
        ctx = dict(session["questionnaire_context"])
    assert ctx["GOAL_ASKED"] is False
    with client.session_transaction() as s:
        s["questionnaire_context"] = ctx
    r = client.get("/utils/final-questionnaire?questionnaire_file=%s&continuation_url=/x" % BLOCK_Q)
    html = _visible(r.get_data(as_text=True))
    assert r.status_code == 200 and "Questionnaire for Approach" in html and "%%" not in html
    assert 'name="p1a_accuracy"' in html
    for word in GOAL_WORDS:
        assert word not in html, word


# ---- the final page ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("scope", ["every_list", "legacy"])
@pytest.mark.parametrize("goal_scope", ["study", "block"])
def test_the_final_page_shows_no_goal_without_a_goal(env, scope, goal_scope):
    app, pid, order, labels = env
    from server.plugins.steering.routes import study

    conf = normalize_study_config(dict(SETTINGS, selection_scope=scope, goal_scope=goal_scope))
    with app.test_request_context("/"):
        from flask import session

        session.update(participation_id=pid, approach_order=order, approach_labels=labels, approach_order_logged=True)
        goals.remember_study_goal("a stale goal")  # a goal that is not asked for is never shown
        goals.remember_goal(0, "a stale goal")
        study._set_final_questionnaire_context(conf)
        html = session["questionnaire_context"]["RECALL_HTML"]
    assert html and "goal" not in html.lower() and "a stale goal" not in html
    asked = normalize_study_config(dict(SETTINGS, selection_scope=scope, goal_scope=goal_scope, require_goal=True))
    with app.test_request_context("/"):
        from flask import session

        session.update(participation_id=pid, approach_order=order, approach_labels=labels, approach_order_logged=True)
        goals.remember_study_goal("robots")
        goals.remember_goal(0, "robots")
        study._set_final_questionnaire_context(asked)
        assert "Your goal" in session["questionnaire_context"]["RECALL_HTML"]


def test_the_recall_aid_of_the_earlier_page_keeps_its_goal_line_unless_told_otherwise():
    blocks = [{"name": "Approach A", "goal": None, "items": []}]
    assert "(no goal was stated)" in recall.render_recall_html(blocks)
    assert "goal" not in recall.render_recall_html(blocks, show_goal=False).lower()


# ---- the steering page, the completeness check, the monitor -------------------------------------------------------------

@pytest.mark.parametrize("require", [False, True])
def test_the_line_above_the_list_names_a_goal_only_when_one_is_asked(require):
    page = _markup(_render("sliders", ["sliders", "reset"], block_goal="A light comedy", require_goal=require))
    assert ('class="steer-goal"' in page) is require
    assert ("A light comedy" in page) is require


@pytest.mark.parametrize("goal_scope", ["study", "block"])
def test_completeness_does_not_wait_for_a_goal_when_none_is_asked(goal_scope):
    events = [{"type": "study-started", "approach_index": None, "iteration": None, "seq": 1}]
    off = completeness.evaluate(dict(SETTINGS, goal_scope=goal_scope), events)["missing"]
    assert not [m for m in off if "goal" in m]
    on = completeness.evaluate(dict(SETTINGS, goal_scope=goal_scope, require_goal=True), events)["missing"]
    assert [m for m in on if "goal" in m]


def test_the_study_monitor_names_no_goal_page_without_a_goal():
    events = [{"type": "elicitation-completed", "approach_index": None}]
    off = study_monitor.where_now(events, dict(SETTINGS, goal_scope="block"), [0, 1])
    on = study_monitor.where_now(events, dict(SETTINGS, goal_scope="block", require_goal=True), [0, 1])
    assert off["text"].endswith("first list") and on["text"].endswith("goal")
