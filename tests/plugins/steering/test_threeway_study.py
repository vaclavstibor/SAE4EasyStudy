"""The three-way interface study (THREEWAY.md): the config, the order over the 6 orders in permuted blocks of 6 with
refill, neutral labels A/B/C, the after-block questionnaire per block, and the final page that ranks the approaches
(no ties; the ranks and the pairwise choices mapped back to s, t, c). Runs without torch."""

import json
import math
import re
import shutil
import subprocess
import sys
import types
from collections import Counter
from datetime import datetime, timedelta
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
from server.plugins.steering.service import assignment, ranking, recall  # noqa: E402
from server.plugins.steering.service import participation as part  # noqa: E402
from server.plugins.steering.study_config import model_page_control, normalize_study_config  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
CONFIG = json.loads((REPO / "qa/configs/study_s_t_c.json").read_text(encoding="utf-8"))
TWO_WAY = json.loads((REPO / "qa/configs/study_s_vs_t.json").read_text(encoding="utf-8"))
FINAL_Q = CONFIG["questionnaire_file"]


# ---- the config ------------------------------------------------------------------------------------


def test_the_config_has_s_t_c_with_selection_weight_0_everywhere():
    conf = normalize_study_config(CONFIG)
    assert [m["id"] for m in conf["models"]] == ["s", "t", "c"]
    assert [model_page_control(conf, m)[0] for m in conf["models"]] == ["sliders", "text", "examples"]
    assert all(m["selection_signal_weight"] == 0 for m in conf["models"]) and conf["selection_signal_weight"] == 0
    assert CONFIG["selection_signal_weight"] == 0 and all(m["selection_signal_weight"] == 0 for m in CONFIG["models"])
    assert conf["comparison_mode"] == "sequential" and conf["randomize_approach_order"] is True
    assert conf["require_goal"] is True and conf["num_iterations"] == 3 and conf["reranking_strategy"] == "latent-centroid"
    c = conf["models"][2]
    assert c["enabled_modalities"] == ["examples", "reset"]
    # author 2026-12-10: a text clause and a click request move the user by half the artifact's length
    # (0.5 * 0.264525), set in BOTH keys so that the two stay equally long; the slider step is not affected
    half = 0.5 * 0.264525
    assert c["example_step"] == {"act": "dense", "k": 20, "nonneg": False, "dictionary": "decoder", "top_n": 5,
                                 "step_norm": pytest.approx(half)}
    assert conf["models"][1]["text_bridge"]["step_norm"] == pytest.approx(half)
    assert "step_norm" not in CONFIG["models"][0].get("text_bridge", {})
    # S and T are the approved two-way conditions; only the selection weight changed (0.25 -> 0) and, on
    # 2026-12-10, the text step length
    for new, old in zip(CONFIG["models"][:2], TWO_WAY["models"]):
        strip = lambda m: {k: ({kk: vv for kk, vv in v.items() if kk != "step_norm"} if k == "text_bridge" else v)
                           for k, v in m.items() if k != "selection_signal_weight"}
        assert strip(new) == strip(old)
    for m in CONFIG["models"]:
        assert m["phase_questionnaire_file"] == "sae_interface_study_block_questionnaire.html"
    assert (REPO / "server/static/questionnairs" / FINAL_Q).exists()
    assert "Approach A, Approach B and Approach C" in CONFIG["text_overrides"]["study_intro"]
    # every participant-visible time statement (orchestrator 2026-11-27)
    assert CONFIG["time_estimate"] == "about 30 to 35 minutes"
    assert "It takes about 30 to 35 minutes." in CONFIG["text_overrides"]["study_intro"]
    blob = json.dumps(CONFIG)
    assert len(re.findall(r"\d+ (?:to \d+ )?minutes", blob)) == 2


def test_one_attention_check_per_block_three_in_all():
    html = (REPO / "server/static/questionnairs/sae_interface_study_block_questionnaire.html").read_text(encoding="utf-8")
    assert 'name="p_attention_check"' in html  # today's item, in the after-block questionnaire of every block
    assert len({m["phase_questionnaire_file"] for m in CONFIG["models"]}) == 1 and len(CONFIG["models"]) == 3
    final = (REPO / "server/static/questionnairs" / FINAL_Q).read_text(encoding="utf-8")
    assert "attention" not in final.lower().replace("no attention check here", "")


# ---- the order: 6 orders, permuted blocks of 6, freed slots refilled -----------------------------------


def test_sixty_completers_fill_each_of_the_six_orders_ten_times_with_dropouts_refilled():
    seed, now, recs, done = "study-3way", datetime(2026, 12, 10, 9), [], Counter()
    rng = __import__("random").Random(7)
    i = 0
    while sum(done.values()) < 60:
        now += timedelta(minutes=20)
        slot, released = assignment.pick_slot(recs, now)
        for r in recs:
            if r["id"] in released:
                r["released"] = True
        drops = rng.random() < 0.2
        recs.append({"id": i, "slot": slot, "finished": not drops, "joined": now, "released": False})
        if not drops:
            done[tuple(assignment.order_for_slot(3, seed, slot))] += 1
        else:
            now += timedelta(hours=4)  # the dropout's slot is freed after the timeout and handed on
        i += 1
    assert len(assignment.all_orders(3)) == math.factorial(3) == 6
    assert sorted(done.values()) == [10] * 6


def test_the_app_assigns_orders_and_labels_for_three_approaches(tmp_path):
    app = make_app(tmp_path, settings=CONFIG)
    with app.app_context():
        got = []
        for n in range(12):
            pid = add_participation("u3-%d" % n)
            got.append(part.assign_counterbalanced(db.session.get(Participation, pid), 3))
        orders = Counter(tuple(o) for o, _ in got)
        assert sorted(orders.values()) == [2] * 6  # two complete blocks of 6
        for order, labels in got:
            assert sorted(labels) == ["A", "B", "C"] and sorted(order) == [0, 1, 2]
        extra = json.loads(db.session.get(Participation, pid).extra_data)
        assert extra["approach_labels"] == got[-1][1] and extra["approach_order"] == got[-1][0]
        assert len({tuple(l) for _, l in got}) > 1  # labels drawn per participant
        db.session.remove()


# ---- the ranking -------------------------------------------------------------------------------------


def _answers(per_criterion):
    """{criterion: "BAC"} (best first) -> the form answers."""
    out = {}
    for field, order in per_criterion.items():
        for place, label in enumerate(order, start=1):
            out[ranking.rank_field(field, label)] = str(place)
    return out


def test_ranks_are_read_mapped_back_and_give_the_pairwise_choices():
    labels = ["B", "C", "A"]  # labels[i] = the label of approach i: s = B, t = C, c = A
    answers = _answers({"r1_preference": "ABC", "r2_better_recs": "BCA", "r3_more_control": "CAB", "r4_easier": "BAC"})
    ranks, problems = ranking.read_ranks(answers, labels)
    assert problems == [] and ranks["r1_preference"] == {"A": 1, "B": 2, "C": 3}
    l2c = assignment.label_to_condition(["s", "t", "c"], labels)
    assert l2c == {"B": "s", "C": "t", "A": "c"}
    rc = ranking.ranks_to_conditions(ranks, l2c)
    assert rc["r1_preference"] == {"c": 1, "s": 2, "t": 3} and rc["r3_more_control"] == {"t": 1, "c": 2, "s": 3}
    pw = ranking.pairwise_from_ranks(rc, ["s", "t", "c"])
    assert pw["r1_preference"] == {"s_vs_t": "s", "s_vs_c": "c", "t_vs_c": "c"}
    assert pw["r4_easier"] == {"s_vs_t": "s", "s_vs_c": "s", "t_vs_c": "c"}  # B (s) 1st, A (c) 2nd, C (t) 3rd
    assert ranking.RANK_FIELDS == ("r1_preference", "r2_better_recs", "r3_more_control", "r4_easier")


def test_ties_missing_places_and_bad_values_are_refused():
    labels = ["A", "B", "C"]
    good = _answers({f: "ABC" for f in ranking.RANK_FIELDS})
    assert ranking.read_ranks(good, labels)[1] == []
    tie = dict(good, r2_better_recs_B="1")
    assert ranking.read_ranks(tie, labels)[1] == ["r2_better_recs: two approaches share a place"]
    missing = {k: v for k, v in good.items() if k != "r3_more_control_C"}
    assert ranking.read_ranks(missing, labels)[1] == ["r3_more_control: no rank for approach C"]
    bad = dict(good, r4_easier_A="4")
    assert "r4_easier: rank '4' of approach A is not 1..3" in ranking.read_ranks(bad, labels)[1]
    assert ranking.is_ranking_page(good) and not ranking.is_ranking_page({"f1_preference": "A"})


def test_the_ranking_markup_has_a_row_per_approach_in_the_fixed_order_a_b_c_and_is_escaped():
    html = ranking.render_ranking_html(["B", "A", "C"])
    assert html.count('ranking-question"') == 4 and html.count('class="ranking-row"') == 12
    rows = re.findall(r'<th scope="row">Approach ([A-Z])</th>', html)
    assert rows == ["A", "B", "C"] * 4  # fixed order (the random label mapping balances position), not block order
    assert html.count('type="radio"') == 4 * 3 * 3 and html.count(" required") == 12
    assert 'name="r3_more_control_B" value="2"' in html
    assert ranking.render_ranking_html(["<x>"]).count("<x>") == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_rankings_page_script_parses(tmp_path):
    path = tmp_path / "ranking.js"
    path.write_text(ranking._JS, encoding="utf-8")
    assert subprocess.run(["node", "--check", str(path)], capture_output=True, timeout=30).returncode == 0
    assert '"' not in ranking._JS  # it lives in an HTML attribute


# ---- the final page through the routes ------------------------------------------------------------------


@pytest.fixture()
def env(tmp_path, monkeypatch):
    yield from _env(tmp_path, monkeypatch, CONFIG)


def _env(tmp_path, monkeypatch, settings):
    app = make_app(tmp_path, settings=settings)
    from server.platform.participant_flow import routes as flow_routes
    from server.platform.shared import questionnaire_cache
    from server.plugins.steering.plugin import bp as steering_bp

    root = tmp_path / "root"
    shutil.copytree(REPO / "server" / "static" / "questionnairs", root / "static" / "questionnairs")
    monkeypatch.setattr(questionnaire_cache, "get_abs_project_root_path", lambda: root)
    monkeypatch.setattr(flow_routes, "get_abs_project_root_path", lambda: root)
    app.jinja_env.globals["csrf_token"] = lambda: "tok"
    app.register_blueprint(steering_bp)
    app.register_blueprint(flow_routes.bp)
    with app.app_context():
        pid = add_participation("u-3way")
        order, labels = part.assign_counterbalanced(db.session.get(Participation, pid), 3)
        client = app.test_client()
        with client.session_transaction() as s:
            s.update({"participation_id": pid, "user_study_id": 1, "user_study_guid": "g1", "approach_order": order,
                      "approach_order_logged": True, "approach_labels": labels, "current_phase": 2, "iteration": 4,
                      "goals_by_phase": {"0": "goal one", "1": "goal two", "2": "goal three"}})
        yield app, pid, order, labels, client
        db.session.remove()


FORM_REST = {"final_questionnaire_data": "final_questionnaire_data", "csrf_token": "x", "know_author": "no",
             "h_purpose_text": "comparing three interfaces", "demo_age_band": "25-34", "demo_field": "cs_it",
             "demo_movie_familiarity": "4"}


def test_the_final_page_shows_the_recall_aid_for_three_blocks_and_the_rankings(env):
    app, pid, order, labels, client = env
    r = client.get("/sae_steering/finish-user-study")
    assert r.status_code == 302 and FINAL_Q in r.headers["Location"]
    page = client.get(r.headers["Location"]).get_data(as_text=True)
    assert "%%" not in page and page.count('class="card mb-3 recall-block"') == 3
    letters = [labels[i] for i in order]  # the label of each block, in block order
    for goal in ("goal one", "goal two", "goal three"):
        assert goal in page
    rows = re.findall(r'<th scope="row">Approach ([A-Z])</th>', page)
    assert rows == ["A", "B", "C"] * 4 and sorted(letters) == ["A", "B", "C"]
    recall = re.findall(r'<h5 class="card-title">Approach ([A-Z])</h5>', page)
    assert recall == letters  # the recall aid stays in block order
    assert page.index('id="recall-aid"') < page.index('id="ranking"')
    assert 'name="f1_preference"' not in page


def _final_page_with_blocks(client, order, labels):
    with client.session_transaction() as s:
        s["approach_order"], s["approach_labels"] = order, labels
    r = client.get("/sae_steering/finish-user-study")
    return client.get(r.headers["Location"]).get_data(as_text=True)


def test_the_recall_aid_says_how_each_block_was_steered(env):
    """Q3 (author 2026-11-28): one neutral line per block from the block's own control; a block order and labels that
    are not the identity (block 1 = approach c labelled A, block 2 = s labelled B, block 3 = t labelled C)."""
    app, pid, order, labels, client = env
    assert CONFIG["recall_steering_line"] is True
    page = _final_page_with_blocks(client, [2, 0, 1], ["B", "C", "A"])
    got = re.findall(r'<h5 class="card-title">Approach ([A-Z])</h5>.*?<p class="recall-steered">([^<]*)</p>',
                     page, re.S)
    assert got == [("A", "You steered by marking movies as more or less like this."),
                   ("B", "You steered by moving sliders."), ("C", "You steered by typing a request.")]
    # display only: the ranking rows and their fields are unchanged
    assert re.findall(r'<th scope="row">Approach ([A-Z])</th>', page) == ["A", "B", "C"] * 4


def test_the_recall_line_is_absent_with_the_option_off(tmp_path, monkeypatch):
    settings = {k: v for k, v in CONFIG.items() if k != "recall_steering_line"}
    gen = _env(tmp_path, monkeypatch, settings)
    app, pid, order, labels, client = next(gen)
    try:
        page = _final_page_with_blocks(client, [2, 0, 1], ["B", "C", "A"])
        assert page.count('class="card mb-3 recall-block"') == 3 and "recall-steered" not in page
        assert "You steered by" not in page
    finally:
        gen.close()


def test_a_valid_ranking_is_stored_with_the_conditions_and_the_pairwise_choices(env):
    app, pid, order, labels, client = env
    l2c = {labels[i]: cond for i, cond in enumerate(["s", "t", "c"])}
    c2l = {v: k for k, v in l2c.items()}
    best_first = {"r1_preference": "cst", "r2_better_recs": "tsc", "r3_more_control": "sct", "r4_easier": "cts"}
    form = dict(FORM_REST, **_answers({f: "".join(c2l[c] for c in conds) for f, conds in best_first.items()}))
    r = client.post("/sae_steering/_complete-study", data=form)
    assert r.status_code == 302 and "finish" in r.headers["Location"]
    (event,) = StudyEvent.query.filter_by(participation_id=pid, type="final-questionnaire").all()
    p = event.payload
    assert p["label_to_condition"] == l2c
    for f, conds in best_first.items():
        assert p["rank_conditions"][f] == {c: i + 1 for i, c in enumerate(conds)}
    assert p["rank_pairwise"]["r1_preference"] == {"s_vs_t": "s", "s_vs_c": "c", "t_vs_c": "c"}
    assert "forced_choice_conditions" not in p
    out = redact_payload("final-questionnaire", p)  # the anonymised export keeps the ranks
    assert out["rank_conditions"] == p["rank_conditions"] and out["answers"]["r2_better_recs_%s" % c2l["t"]] == "1"
    assert out["answers"]["h_purpose_text"] == WITHHELD


def test_a_tie_is_refused_the_page_comes_back_and_nothing_is_stored(env):
    app, pid, order, labels, client = env
    form = dict(FORM_REST, **_answers({f: "ABC" for f in ranking.RANK_FIELDS}))
    form["r2_better_recs_B"] = "1"  # A and B both first
    r = client.post("/sae_steering/_complete-study", data=form)
    assert r.status_code == 302 and "finish-user-study" in r.headers["Location"] and "rank_error=1" in r.headers["Location"]
    assert StudyEvent.query.filter_by(participation_id=pid, type="final-questionnaire").count() == 0
    assert StudyEvent.query.filter_by(participation_id=pid, type="study-complete").count() == 0
    (rejected,) = [e for e in StudyEvent.query.filter_by(participation_id=pid, type="ui-event").all()
                   if e.payload.get("action") == "final-ranking-rejected"]
    again = client.get(r.headers["Location"])
    assert again.status_code == 302 and "hint_override=Please+give+each+approach" in again.headers["Location"]
