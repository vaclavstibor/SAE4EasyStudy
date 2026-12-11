"""Items 3-5: the goal before each block, the after-block questionnaire and the final page.

Runs without torch/tensorflow (the heavy ``imdb`` import is stubbed if missing):
    python -m pytest --noconftest tests/plugins/steering/test_goal_and_questionnaires.py
"""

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

from server.platform.eventlog.export import WITHHELD, redact_payload  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import assignment, audit, goals, recall  # noqa: E402
from server.plugins.steering.service import participation as part  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[3] / "server"
BLOCK_Q = "sae_interface_study_block_questionnaire.html"
FINAL_Q = "sae_interface_study_final_questionnaire.html"
SETTINGS = {
    "dataset": "ml-32m-filtered",
    "models": [
        {"id": "s", "name": "Sliders and search", "base": "elsa", "sae": "TopKSAE-1024",
         "enabled_modalities": ["sliders", "reset"], "phase_questionnaire_file": BLOCK_Q},
        {"id": "t", "name": "Text only", "base": "elsa", "sae": "TopKSAE-1024",
         "enabled_modalities": ["text"], "phase_questionnaire_file": BLOCK_Q},
    ],
    "comparison_mode": "sequential",
    "randomize_approach_order": True,
    "require_goal": True,
    "goal_scope": "block",  # the goal per block (the earlier behaviour); the study goal is tested in test_study_ui_backend.py
    "selection_scope": "legacy",
    "num_iterations": 3,
    "questionnaire_file": FINAL_Q,
}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """A tiny app with the steering and the participant-flow blueprints; questionnaire cache in tmp."""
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
        pid = add_participation("u-goal")
        order, labels = part.assign_counterbalanced(db.session.get(Participation, pid), 2)
        yield app, pid, order, labels
        db.session.remove()


def _login(client, pid, order, labels, phase=0, iteration=1):
    with client.session_transaction() as s:
        s["participation_id"] = pid
        s["user_study_id"] = 1
        s["user_study_guid"] = "g1"
        s["approach_order"] = order
        s["approach_order_logged"] = True
        s["approach_labels"] = labels
        s["current_phase"] = phase
        s["iteration"] = iteration


def _events(pid, etype):
    return StudyEvent.query.filter_by(participation_id=pid, type=etype).order_by(StudyEvent.seq).all()


# --- item 3: the goal -------------------------------------------------------------------------


def test_clean_goal_rules():
    assert goals.clean_goal("  a light\n comedy  ") == ("a light comedy", None)
    assert goals.clean_goal("")[1] and goals.clean_goal("   ")[1]
    assert goals.clean_goal("x" * 200)[1] is None
    assert goals.clean_goal("x" * 201)[1]
    assert goals.GOAL_MAX_CHARS == 200


def test_goal_is_required_before_iteration_one_and_stored_in_the_event_log(env):
    app, pid, order, labels = env
    client = app.test_client()
    _login(client, pid, order, labels, phase=0)
    # the steering page sends a participant without a goal to the goal page
    r = client.get("/sae_steering/steering")
    assert r.status_code == 302 and r.headers["Location"].endswith("/sae_steering/goal")
    page = client.get("/sae_steering/goal")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "Approach " + labels[order[0]] in html  # neutral label, not the configured name
    assert "Sliders and search" not in html and "Text only" not in html
    assert 'maxlength="200"' in html and "required" in html
    # empty and too long are refused, nothing is written
    assert client.post("/sae_steering/goal", data={"goal": "   "}).status_code == 400
    assert client.post("/sae_steering/goal", data={"goal": "y" * 201}).status_code == 400
    assert _events(pid, "goal-text") == []
    # a valid goal is stored as a goal-text event of block 0, then the participant moves on
    r = client.post("/sae_steering/goal", data={"goal": "A light comedy for <Friday>"})
    assert r.status_code == 302 and r.headers["Location"].endswith("/sae_steering/steering")
    (event,) = _events(pid, "goal-text")
    assert event.payload["text"] == "A light comedy for <Friday>"
    assert event.approach_index == 0 and event.iteration == 1
    assert goals.goal_from_log(pid, 0) == "A light comedy for <Friday>"
    # the goal page is not shown again for this block ...
    assert client.get("/sae_steering/goal").headers["Location"].endswith("/sae_steering/steering")
    # ... but the next block asks again
    _login(client, pid, order, labels, phase=1)
    assert client.get("/sae_steering/goal").status_code == 200
    # a reload after iteration 1 never asks for a goal
    _login(client, pid, order, labels, phase=1, iteration=2)
    assert client.get("/sae_steering/goal").headers["Location"].endswith("/sae_steering/steering")


def test_goal_is_free_text_withheld_from_an_anonymised_export():
    out = redact_payload("goal-text", {"text": "my private goal", "field": "block-goal"})
    assert out["text"] == WITHHELD and out["field"] == "block-goal"


def test_completeness_expects_a_goal_per_block_when_required():
    from server.plugins.steering.service import completeness

    conf = dict(SETTINGS, randomize_approach_order=False)
    events = [{"type": "study-started", "approach_index": None, "iteration": None, "seq": 1}]
    verdict = completeness.evaluate(conf, events)
    assert "approach 0: goal-text" in verdict["missing"] and "approach 1: goal-text" in verdict["missing"]
    conf["require_goal"] = False
    assert "approach 0: goal-text" not in completeness.evaluate(conf, events)["missing"]


# --- item 4: the after-block questionnaire --------------------------------------------------------

BLOCK_ITEMS = {  # field -> exact wording (A-items: the slider study's questionnaire)
    "p1a_accuracy": "The recommendations matched my movie preferences.",
    "p1b_novelty": "The system suggested interesting movies I would not have found on my own.",
    "p1c_diversity": "The recommended movies were sufficiently diverse (not all very similar).",
    "p2a_control": "I felt I had meaningful control over what was recommended to me.",
    "p2b_convergence": "Over successive iterations, the recommendations got closer to what I wanted.",
    "p2d_correction_ease": "When the recommendations were not right, I could correct them easily.",
    "p5a_satisfaction": "Overall, I am satisfied with this recommendation approach.",
    "e1_easy_to_use": "This interface is easy to use.",  # UMUX-Lite (Lewis et al. 2013), with E3
    "e2_quick_understanding": "I quickly understood how to change the recommendations.",
    "e3_capabilities": "This interface's capabilities meet my requirements.",  # UMUX-Lite
    "x1_concepts_clear": "The names of the concepts were clear to me.",  # exploratory (review R5)
    "g1_goal_met": "The final list met the goal I stated.",
    "p_attention_check": "The recommender system provided many tips on interesting computer games.",
}


def test_block_questionnaire_has_the_items_in_the_slider_studys_wording():
    html = (ROOT / "static/questionnairs" / BLOCK_Q).read_text(encoding="utf-8")
    old = (ROOT / "static/questionnairs/sae_explicit_feedback_approach_questionnaire.html").read_text(
        encoding="utf-8"
    )
    for field, wording in BLOCK_ITEMS.items():
        assert wording in html, field
        values = re.findall(r'name="%s" value="(\d)"' % field, html)
        assert values == list("1234567"), field  # 7-point
        assert html.count('name="%s" value="1" required' % field) == 1, field
    for field in ("p1a_accuracy", "p1b_novelty", "p1c_diversity", "p2a_control", "p2b_convergence",
                  "p2d_correction_ease", "p5a_satisfaction", "p_attention_check"):
        assert BLOCK_ITEMS[field] in old  # really the existing wording
    # nothing else of the slider study's block questionnaire is asked
    assert not re.search(r'name="p(2c|2e|3a|3b|4[a-h]|5b|5c)_', html)


def test_block_questionnaire_keeps_the_attention_check():
    from server.plugins.steering.results import attention_checks as ac

    assert ac.evaluate_for_file(BLOCK_Q, {"p_attention_check": "2"}) is True
    assert ac.evaluate_for_file(BLOCK_Q, {"p_attention_check": "6"}) is False


def test_block_questionnaire_page_shows_label_and_goal_again(env):
    app, pid, order, labels = env
    client = app.test_client()
    _login(client, pid, order, labels, phase=0)
    with client.session_transaction() as s:
        s["questionnaire_context"] = {"APPROACH": "Approach B", "GOAL": "see <b>noir</b> films"}
    r = client.get("/utils/final-questionnaire?questionnaire_file=%s&continuation_url=/x" % BLOCK_Q)
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    assert "Questionnaire for Approach B" in html
    assert "see &lt;b&gt;noir&lt;/b&gt; films" in html and "<b>noir</b>" not in html  # escaped
    assert "%%" not in html
    assert html.index("see &lt;b&gt;noir") < html.index('name="g1_goal_met"')


def test_the_study_context_carries_the_goal_and_the_neutral_label(env):
    app, pid, order, labels = env
    from server.plugins.steering.routes import study

    with app.test_request_context("/"):
        from flask import session

        session.update(participation_id=pid, approach_order=order, approach_labels=labels,
                       approach_order_logged=True, current_phase=1)
        goals.remember_goal(1, "something with robots")
        study._set_approach_questionnaire_context(SETTINGS, 1)
        ctx = session["questionnaire_context"]
        assert ctx["GOAL"] == "something with robots"
        assert ctx["APPROACH"] == "Approach " + labels[order[1]]
        assert ctx["GOAL_LABEL"] == "Your goal for " + ctx["APPROACH"]


# --- item 5: the final page --------------------------------------------------------------------------


def test_final_questionnaire_has_forced_choices_without_same_and_the_probes():
    html = (ROOT / "static/questionnairs" / FINAL_Q).read_text(encoding="utf-8")
    html = re.sub(r"<!--.*?-->", "", html, flags=re.S)  # the file's own comment mentions "same"
    for field, text in (
        ("f1_preference", "Which approach did you prefer overall?"),
        ("f2_better_recs", "Which gave you better recommendations?"),
        ("f3_more_control", "Which gave you more control over the recommendations?"),
        ("f4_easier", "Which was easier to use?"),
    ):
        assert text in html
        assert re.findall(r'name="%s" value="([^"]*)"' % field, html) == ["A", "B"]  # no "same"
        assert 'name="%s" value="A" required' % field in html
    assert "same" not in html.lower().replace("the same", "")
    assert "Do you know the author of this study personally?" in html
    assert re.findall(r'name="know_author" value="([^"]*)"', html) == ["yes", "no"]
    assert "What do you think this study was testing?" in html
    assert 'name="demo_age_band"' in html and 'name="demo_field"' in html
    assert len(re.findall(r'name="demo_movie_familiarity" value="\d"', html)) == 5
    assert 'name="comment_text"' in html and "optional" in html
    assert "%%RECALL_HTML%%" in html
    assert "data-attention-checks" not in html  # the block questionnaires carry the checks


def test_recall_html_is_escaped_and_lists_label_goal_and_titles():
    html = recall.render_recall_html([
        {"name": "Approach A", "goal": "<script>x</script>",
         "items": [{"title": "Alien & Co", "url": "https://img.example/a.jpg"},
                   {"title": "No image", "url": ""},
                   {"title": "Bad", "url": "javascript:alert(1)"}]},
        {"name": "Approach B", "goal": None, "items": []},
    ])
    assert "Approach A" in html and "Approach B" in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "Alien &amp; Co" in html and 'src="https://img.example/a.jpg"' in html
    assert "javascript:" not in html.split("<img")[-1] and html.count("<img") == 1
    assert "(no goal was stated)" in html and "(no list was shown)" in html


def test_recall_aid_reads_the_last_list_of_each_block(env):
    app, pid, order, labels = env
    rows = lambda tag, n: [  # noqa: E731
        {"movie_idx": i, "title": "%s %d" % (tag, i), "metadata": "Drama", "url": "https://i/%d.jpg" % i}
        for i in range(n)
    ]
    with app.test_request_context("/"):
        from flask import session

        session.update(participation_id=pid, approach_order=order, approach_labels=labels,
                       approach_order_logged=True)
        for tag, n, iteration in (("first", 3, 1), ("last", 12, 3)):
            audit.record_recommendation_set(rows(tag, n), participation_id=pid, approach_index=0,
                                            iteration=iteration, list_id="recs-single",
                                            steering_mode="sliders", debug_payload={})
    items = recall.last_list(pid, 0)
    assert len(items) == recall.THUMBNAILS_PER_BLOCK
    assert items[0] == {"title": "last 0", "url": "https://i/0.jpg"}
    assert recall.last_list(pid, 1) == []


def test_forced_choices_map_back_to_conditions():
    # approach 0 (s) is labelled "B", approach 1 (t) "A"
    ids, labels = ["s", "t"], ["B", "A"]
    answers = {"f1_preference": "A", "f2_better_recs": "B", "f3_more_control": "a", "f4_easier": "?"}
    got = assignment.forced_choice_conditions(answers, ids, labels)
    assert got == {"f1_preference": "t", "f2_better_recs": "s", "f3_more_control": "t", "f4_easier": None}
    assert assignment.label_to_condition(ids, labels) == {"B": "s", "A": "t"}


def test_completing_the_study_stores_the_final_answers_with_the_condition_mapping(env):
    app, pid, order, labels = env
    client = app.test_client()
    _login(client, pid, order, labels, phase=1)
    form = {"final_questionnaire_data": "final_questionnaire_data", "csrf_token": "x",
            "f1_preference": "A", "f2_better_recs": "A", "f3_more_control": "B",
            "f4_easier": "B", "know_author": "no", "h_purpose_text": "comparing two interfaces",
            "demo_age_band": "25-34", "demo_field": "cs_it", "demo_movie_familiarity": "4"}
    r = client.post("/sae_steering/_complete-study", data=form)
    assert r.status_code == 302
    (event,) = _events(pid, "final-questionnaire")
    p = event.payload
    # the model ids in config order are s, t; labels[i] belongs to approach i
    to_cond = {labels[0]: "s", labels[1]: "t"}
    assert p["label_to_condition"] == to_cond
    assert p["forced_choice_conditions"] == {
        "f1_preference": to_cond["A"], "f2_better_recs": to_cond["A"],
        "f3_more_control": to_cond["B"], "f4_easier": to_cond["B"],
    }
    assert p["answers"]["know_author"] == "no" and p["answers"]["f1_preference"] == "A"
    # anonymised export: choices stay, free text goes
    from server.platform.eventlog.export import redact_payload as red

    out = red("final-questionnaire", p)
    assert out["answers"]["f1_preference"] == "A" and out["answers"]["h_purpose_text"] == WITHHELD
    assert out["forced_choice_conditions"] == p["forced_choice_conditions"]


def test_final_page_renders_the_recall_aid_above_the_forced_choices(env):
    app, pid, order, labels = env
    client = app.test_client()
    _login(client, pid, order, labels, phase=1)
    blocks = [{"name": "Approach A", "goal": "robots", "items": [{"title": "Metropolis", "url": ""}]},
              {"name": "Approach B", "goal": "<i>noir</i>", "items": []}]
    with client.session_transaction() as s:
        s["questionnaire_context"] = {"RECALL_HTML": recall.render_recall_html(blocks)}
    r = client.get("/utils/final-questionnaire?questionnaire_file=%s&continuation_url=/x" % FINAL_Q)
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "%%" not in html
    assert "Your goal:</strong> <em>robots" in html and "&lt;i&gt;noir&lt;/i&gt;" in html
    assert html.index('id="recall-aid"') < html.index('name="f1_preference"')
