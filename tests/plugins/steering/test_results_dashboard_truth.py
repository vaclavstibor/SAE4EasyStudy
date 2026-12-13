"""The results page tells the truth about the three-way study (S sliders, T text, C clicks; 2026-11-28 audit).

A small fixed data set is written through the app's own audit layer, in the order the app writes it (the order is
assigned by get_effective_models, which also creates the study run): participant 1 (direct, order c, s, t) finishes
and uses every control; participant 2 (Prolific, order s, t, c) leaves in the middle of block 2; participant 3 is a
test participation (left out of every figure). Every figure of the page's endpoints is checked against values
written here by hand. Runs without torch:

    python -m pytest --noconftest tests/plugins/steering/test_results_dashboard_truth.py
"""

import datetime
import io
import json
import sys
import types
import zipfile
from pathlib import Path

import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog import export as export_mod  # noqa: E402
from server.platform.eventlog import routes as eventlog_routes  # noqa: E402
from server.platform.eventlog import writer  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation, UserStudy  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import audit, completeness  # noqa: E402
from server.plugins.steering.service import participation as part  # noqa: E402
from tests._minimal_app import make_app  # noqa: E402
from tests.plugins.steering.flow_env import REGISTRY, Loader  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
# the configuration before the study-page redesign of 2026-12-11: these tests build whole participations from events
CONF = json.loads((REPO / "qa/configs/study_s_t_c_legacy_ui.json").read_text(encoding="utf-8"))
CONF["prolific_code"] = "TESTC0DE"
MODELS = CONF["models"]  # s, t, c
BLOCKQ = "sae_interface_study_block_questionnaire.html"
FINALQ = CONF["questionnaire_file"]
T0 = datetime.datetime.utcnow().replace(microsecond=0) - datetime.timedelta(hours=2)


class Clock:
    """The event log's clock: 1 ms per call, or exactly the time set with at()."""

    def __init__(self):
        self.t = T0 - datetime.timedelta(minutes=30)  # the joins and the movie picking come before minute 0

    def at(self, minutes):
        self.t = T0 + datetime.timedelta(minutes=minutes)

    def __call__(self):
        now = self.t
        self.t += datetime.timedelta(milliseconds=1)
        return now


def _list(pos, k):
    """The 20 movie ids of list k (1..4) of block position pos (all in the stub catalogue)."""
    base = 100000 + (pos * 4 + (k - 1)) * 20
    return [base + i for i in range(20)]


def _recs(ids):
    return [{"movie_idx": m, "movie_id": m, "title": "Movie %d" % m, "metadata": "Drama"} for m in ids]


class Person:
    """One participant written through the audit layer, in the app's order of writes."""

    def __init__(self, app, clock, pid, order, labels):
        self.app, self.clock, self.pid, self.order, self.labels = app, clock, pid, order, labels
        self.liked = {}

    def ctx(self, phase=0, iteration=1, logged=True):
        """A request of this participant (the session as the app keeps it; the order is logged once, at the intro)."""
        c = self.app.test_request_context("/")
        c.push()
        from flask import session

        session.update({"participation_id": self.pid, "user_study_id": 1, "user_study_guid": "g1",
                        "approach_order": list(self.order), "approach_labels": list(self.labels),
                        "current_phase": phase, "iteration": iteration, "approach_order_logged": logged})
        return c

    def start(self):
        """Intro (the order is logged), the movie picking, block 1 reached."""
        c = self.ctx(logged=False)
        part.get_effective_models(CONF)  # the intro page: the order and the study run
        audit.record_elicitation_completed([100301, 100303, 100305], participation_id=self.pid)
        c.pop()

    def model(self, pos):
        return MODELS[self.order[pos]]

    def show(self, pos, k, iteration, no_steering=None):
        audit.record_recommendation_set(_recs(_list(pos, k)), participation_id=self.pid, approach_index=pos,
                                        iteration=iteration, list_id="recs-single",
                                        steering_mode=self.model(pos)["steering_mode"], debug_payload={},
                                        no_steering=no_steering)

    def select(self, pos, k, rank, action="like"):
        movie = _list(pos, k)[rank - 1]
        audit.record_movie_feedback({"movie_id": movie, "action": action, "rank": rank, "list_id": "recs-single",
                                     "iteration": k}, participation_id=self.pid, approach_index=pos, iteration=k)
        liked = self.liked.setdefault(pos, [])
        if action == "like":
            liked.append(movie)
        else:
            liked.remove(movie)

    def confirm(self, pos, k, final=False):
        audit.record_event("preferences-approved", participation_id=self.pid, approach_index=pos, iteration=k,
                           modality="approval", raw_payload={"liked_movies": list(self.liked.get(pos, [])),
                                                             "is_final_confirmation": final})

    def get_recs(self, pos, k, changed, raw=None, control_state=None):
        """Get Recommendations in round k: the feature-adjustment the controller writes for every approach."""
        audit.record_feature_adjustment(
            participation_id=self.pid, approach_index=pos, raw_adjustments=dict(raw or {}),
            recommendation_adjustments={}, previous_adjustments={}, resulting_adjustments={},
            active_model=self.model(pos), iteration=k, modality=self.model(pos)["steering_mode"], search_context={},
            control_state=list(control_state or []), liked_movies=list(self.liked.get(pos, [])),
            example_adjustments={}, example_metadata={}, cluster_map=REGISTRY["cluster_map"], steering_changed=changed)

    def mark(self, pos, k, rank, direction, previous, marks_now):
        audit.record_example_mark(participation_id=self.pid, approach_index=pos, iteration=k,
                                  movie_id=_list(pos, k)[rank - 1], direction=direction, previous=previous,
                                  trigger="click", rank=float(rank), list_id="recs-single", marks_in_round=marks_now,
                                  shown=[], pending_step_norm=0.0)

    def c_step(self, pos, k, more, less, rounds):
        code = [{"atom_id": "unit_7", "label": "Concept 7", "coef": 0.6}, {"atom_id": "unit_2", "label": "Concept 2",
                                                                            "coef": -0.4}] if more or less else []
        this = {"more_movie_ids": more, "less_movie_ids": less, "kind": "more-minus-less" if more or less else "none",
                "direction_norm": 1.0 if more or less else 0.0, "residual": 0.1, "code": code, "step": [],
                "step_norm": 0.26 if more or less else 0.0}
        out = {"rounds": [{}] * (rounds - 1) + [this], "step_norm_group": 0.26, "step_norm": 0.26,
               "shown": [{"atom_id": "unit_7", "label": "Concept 7", "coef": 0.6, "atoms": ["unit_7"]}]}
        audit.record_example_step(out, [{"movie_id": m} for m in more + less], participation_id=self.pid,
                                  approach_index=pos, iteration=k, active_model=self.model(pos))

    def text(self, pos, k, query, found, trigger="enter"):
        meta = {"segments": [], "text_evidence": "text-bridge"}
        if found:
            meta["text_bridge"] = {"clauses": [{"query": query, "sign": 1, "residual": 0.5, "code": []}],
                                   "code": [{"atom_id": "unit_3", "label": "Concept 3", "coef": 0.8},
                                            {"atom_id": "unit_4", "label": "Concept 3", "coef": 0.2},
                                            {"atom_id": "unit_9", "label": "Concept 9", "coef": -0.5}],
                                   "step_norm": 0.26}
            meta["text_bridge_shown"] = [{"id": "unit_3", "label": "Concept 3", "coef": 1.0, "atoms": ["unit_3", "unit_4"]},
                                         {"id": "unit_9", "label": "Concept 9", "coef": -0.5, "atoms": ["unit_9"]}]
        resolved = types.SimpleNamespace(features=[], adjustments={}, metadata=meta)
        audit.record_text_steering(query, resolved, participation_id=self.pid, approach_index=pos,
                                   active_model=self.model(pos), iteration=k, trigger=trigger, changed=found)

    def finish_block(self, pos, minute, attention, e1):
        self.clock.at(minute)
        audit.complete_approach_run(pos, participation_id=self.pid, summary={
            "approach_name": self.model(pos)["name"], "iterations_used": 4,
            "final_liked_count": len(self.liked.get(pos, [])), "total_slider_changes": 0})
        answers = {"e1_easy_to_use": str(e1), "p2a_control": "4", "p_attention_check": str(attention)}
        audit.record_questionnaire_response("approach", answers, participation_id=self.pid, approach_index=pos,
                                            questionnaire_file=BLOCKQ)


@pytest.fixture()
def study(tmp_path, monkeypatch):
    app = make_app(tmp_path, settings=CONF)
    from flask_login import LoginManager

    from server.plugins.steering.plugin import bp as steering_bp
    from server.plugins.utils import data_loading

    app.config["LOGIN_DISABLED"] = True
    LoginManager(app).user_loader(lambda user_id: None)
    app.register_blueprint(steering_bp)
    app.register_blueprint(eventlog_routes.bp)
    eventlog_routes.register_completeness_provider("sae_steering", completeness.check_study)
    clock = Clock()
    monkeypatch.setattr(writer, "utcnow", clock)
    monkeypatch.setattr(audit, "load_ml_dataset", lambda *a, **kw: Loader())
    monkeypatch.setattr(data_loading, "load_ml_dataset", lambda *a, **kw: Loader())
    monkeypatch.setattr(audit, "load_semantic_clusters", lambda model_id=None, catalogue=None: REGISTRY)
    with app.app_context():
        sid = UserStudy.query.filter_by(guid="g1").first().id
        now = datetime.datetime.utcnow()
        extras = [{"channel": "direct", "participant_code": "D-1"},
                  {"channel": "prolific", "PROLIFIC_PID": "a" * 24, "PROLIFIC_STUDY_ID": "st", "PROLIFIC_SESSION_ID": "se"},
                  {"channel": "direct", "test": True}]
        pids = []
        for i, extra in enumerate(extras):
            p = Participation(user_study_id=sid, time_joined=now - datetime.timedelta(minutes=30 - i), uuid="u%d" % i,
                              language="en", extra_data=json.dumps(extra))
            db.session.add(p)
            db.session.commit()
            pids.append(p.id)
        _participant_1(app, clock, pids[0])
        _participant_2(app, clock, pids[1])
        _participant_3(app, clock, pids[2])
        yield app, pids
        db.session.remove()


def _participant_1(app, clock, pid):
    """Direct, order c, s, t (labels: s=B, t=C, c=A), finishes."""
    p = Person(app, clock, pid, [2, 0, 1], ["B", "C", "A"])
    p.start()
    # block 1: C. round 1: two selections, three marks (one removed again); round 2 nothing; round 3 one mark
    c = p.ctx(phase=0)
    audit.record_goal("my goal C", participation_id=pid, approach_index=0)
    clock.at(0)
    p.show(0, 1, 1)
    p.select(0, 1, 1)
    p.select(0, 1, 2)
    p.confirm(0, 1)
    p.mark(0, 1, 3, 1, 0, 1)
    p.mark(0, 1, 5, -1, 0, 2)
    p.mark(0, 1, 4, 1, 0, 3)
    p.mark(0, 1, 4, 0, 1, 2)
    p.get_recs(0, 1, True)
    p.c_step(0, 1, [_list(0, 1)[2]], [_list(0, 1)[4]], 1)
    p.show(0, 2, 1, no_steering=False)
    p.select(0, 2, 1)
    p.confirm(0, 2)
    p.get_recs(0, 2, False)
    p.c_step(0, 2, [], [], 2)
    p.show(0, 3, 2, no_steering=True)
    p.confirm(0, 3)
    p.mark(0, 3, 2, -1, 0, 1)
    p.get_recs(0, 3, True)
    p.c_step(0, 3, [], [_list(0, 3)[1]], 3)
    p.show(0, 4, 3, no_steering=False)
    p.select(0, 4, 1)
    p.select(0, 4, 1, action="neutral")
    p.select(0, 4, 2)
    p.confirm(0, 4, final=True)
    p.finish_block(0, 6, attention=2, e1=5)  # 6 minutes after its first list; attention check passed
    c.pop()
    # block 2: S. round 1: a displayed slider and a searched one; round 2: reset all controls; round 3 nothing
    c = p.ctx(phase=1)
    audit.record_goal("my goal S", participation_id=pid, approach_index=1)
    clock.at(10)
    p.show(1, 1, 1)
    p.confirm(1, 1)
    audit.record_feature_search("horror", [{"id": "cluster_2", "label": "Concept 2", "match_score": 1.0}],
                                participation_id=pid, approach_index=1, iteration=1, active_model=p.model(1))
    p.get_recs(1, 1, True, raw={"cluster_1": 0.5, "cluster_2": -0.25}, control_state=[
        {"id": "cluster_1", "label": "Concept 1", "before": 0, "after": 0.5, "delta": 0.5, "source": "displayed"},
        {"id": "cluster_2", "label": "Concept 2", "before": 0, "after": -0.25, "delta": -0.25, "source": "search",
         "search_query": "horror"}])
    p.show(1, 2, 1, no_steering=False)
    p.select(1, 2, 3)
    p.confirm(1, 2)
    audit.record_global_reset(participation_id=pid, approach_index=1, iteration=2, trigger="manual-ui-reset",
                              scope="all-features", active_model=p.model(1))
    p.get_recs(1, 2, True)
    p.show(1, 3, 2, no_steering=False)
    p.confirm(1, 3)
    p.get_recs(1, 3, False)
    p.show(1, 4, 3, no_steering=True)
    p.confirm(1, 4, final=True)
    p.finish_block(1, 14, attention=5, e1=3)  # 4 minutes; attention check FAILED (5 is not 1-3)
    c.pop()
    # block 3: T. round 1: a request, one that finds nothing; round 2: the request removed; round 3: a new request
    c = p.ctx(phase=2)
    audit.record_goal("my goal T", participation_id=pid, approach_index=2)
    clock.at(20)
    p.show(2, 1, 1)
    p.select(2, 1, 7)
    p.confirm(2, 1)
    p.text(2, 1, "more comedy", True, trigger="button")
    p.text(2, 1, "please", False)
    p.get_recs(2, 1, True)
    p.show(2, 2, 1, no_steering=False)
    p.confirm(2, 2)
    audit.record_global_reset(participation_id=pid, approach_index=2, iteration=2, trigger="remove",
                              scope="text-request", active_model=p.model(2))
    p.get_recs(2, 2, True)
    p.show(2, 3, 2, no_steering=False)
    p.confirm(2, 3)
    p.text(2, 3, "less violence", True)
    p.get_recs(2, 3, True)
    p.show(2, 4, 3, no_steering=False)
    p.confirm(2, 4, final=True)
    p.finish_block(2, 25, attention=1, e1=6)  # 5 minutes
    c.pop()
    # the final page: ranks under the participant's own letters (s=B, t=C, c=A), mapped back by the app
    c = p.ctx(phase=2)
    ranks = {"r1_preference": {"s": 2, "t": 3, "c": 1}, "r2_better_recs": {"s": 1, "t": 2, "c": 3},
             "r3_more_control": {"s": 1, "t": 3, "c": 2}, "r4_easier": {"s": 3, "t": 1, "c": 2}}
    letter = {"s": "B", "t": "C", "c": "A"}
    answers = {"%s_%s" % (crit, letter[a]): str(r) for crit, per in ranks.items() for a, r in per.items()}
    answers.update({"know_author": "no", "demo_age_band": "25-34"})
    audit.record_questionnaire_response("final", answers, participation_id=pid, questionnaire_file=FINALQ,
                                        derived={"rank_conditions": ranks, "label_to_condition": {v: k for k, v in letter.items()}})
    audit.complete_study_run(pid)
    c.pop()


def _participant_2(app, clock, pid):
    """Prolific, order s, t, c (labels s=A, t=B, c=C); finishes block 1 (S), leaves after round 1 of block 2 (T)."""
    p = Person(app, clock, pid, [0, 1, 2], ["A", "B", "C"])
    p.start()
    c = p.ctx(phase=0)
    audit.record_goal("goal", participation_id=pid, approach_index=0)
    clock.at(60)
    p.show(0, 1, 1)
    p.select(0, 1, 2)
    p.confirm(0, 1)
    p.get_recs(0, 1, True, raw={"cluster_3": 1.0}, control_state=[
        {"id": "cluster_3", "label": "Concept 3", "before": 0, "after": 1.0, "delta": 1.0, "source": "displayed"}])
    p.show(0, 2, 1, no_steering=False)
    p.confirm(0, 2)
    p.get_recs(0, 2, False)
    p.show(0, 3, 2, no_steering=True)
    p.confirm(0, 3)
    p.get_recs(0, 3, False)
    p.show(0, 4, 3, no_steering=True)
    p.confirm(0, 4, final=True)
    p.finish_block(0, 63, attention=3, e1=7)  # 3 minutes
    c.pop()
    c = p.ctx(phase=1)
    audit.record_goal("goal", participation_id=pid, approach_index=1)
    clock.at(70)
    p.show(1, 1, 1)
    p.confirm(1, 1)
    p.text(1, 1, "fewer superheroes", True)
    p.get_recs(1, 1, True)
    p.show(1, 2, 1, no_steering=False)
    c.pop()  # left here


def _participant_3(app, clock, pid):
    """A test participation (the researcher's own walk): every figure leaves it out."""
    p = Person(app, clock, pid, [0, 1, 2], ["A", "B", "C"])
    p.start()
    c = p.ctx(phase=0)
    clock.at(90)
    p.show(0, 1, 1)
    p.select(0, 1, 1)
    p.confirm(0, 1)
    p.get_recs(0, 1, True, raw={"cluster_5": 0.5})
    c.pop()


def _get(app, url):
    r = app.test_client().get(url)
    assert r.status_code == 200, (url, r.status_code, r.get_data(as_text=True)[:300])
    return r.get_json()


# ---- the counts at the top, the data-recording block and the study monitor ----------------------------------------


def test_top_counts_recording_block_and_monitor(study):
    app, (p1, p2, p3) = study
    r = _get(app, "/sae_steering/fetch-results/g1")
    assert r["sample"] == {"participants_total": 2, "participants_completed": 1, "participants_in_progress": 1,
                           "participants_not_finished": 1}
    assert sum(1 for p in r["participants_table"] if p["prolific"]["pid"]) == 1  # "Joined via Prolific"
    m = _get(app, "/sae_steering/study-monitor/g1")
    assert m["totals"] == {"started": 2, "completed": 1, "in_progress": 1, "abandoned": 0, "test": 1, "withdrawn": 0}
    assert [(s["order"], s["channel"], s["completed"], s["in_progress"], s["total"]) for s in m["slots"]] == [
        ("c → s → t", "direct", 1, 0, 1), ("s → t → c", "prolific", 0, 1, 1)]
    assert [(i["participation_id"], i["order"], i["status"], i["last_event"]) for i in m["incomplete"]] == [
        (p2, "s → t → c", "in_progress", "recommendations-shown")]
    s = _get(app, "/eventlog/admin/status/g1")
    assert s["incomplete_participations"] == 0  # "Finished with data missing": participant 1 is complete
    assert s["events_per_minute_5min"] == 0  # every event is two hours old
    rows = {row["participation_id"]: row for row in s["participants"]}
    assert set(rows) == {p1, p2}  # the test participation is left out
    assert rows[p1]["complete"] is True and rows[p1]["finished"] is True and rows[p1]["missing"] == []
    assert rows[p2]["finished"] is False and rows[p2]["complete"] is False  # shown as "not finished", not as NO


# ---- the Overview tab ----------------------------------------------------------------------------------------------


def test_overview_per_approach_figures(study):
    app, _ = study
    c = _get(app, "/sae_steering/fetch-results/g1")["approaches"]["conditions"]
    assert set(c) == {"s", "t", "c"}  # (the JSON answer sorts its keys; the page shows c, s, t)
    # started / finished, lists, selections confirmed per list, rounds without change, minutes per finished block
    assert {a: (c[a]["started"], c[a]["finished"]) for a in c} == {"s": (2, 2), "t": (2, 1), "c": (1, 1)}
    assert {a: c[a]["lists"] for a in c} == {"s": 8, "t": 6, "c": 4}
    assert {a: c[a]["lists_per_finished_block"] for a in c} == {"s": 4.0, "t": 4.0, "c": 4.0}
    assert {a: c[a]["expected_lists_per_block"] for a in c} == {"s": 4, "t": 4, "c": 4}
    # c: lists 1-4 of participant 1: 2, 1, 0, 1 selected (the final list: one selected and unselected, one kept)
    # s: p1 0, 1, 0, 0 and p2 1, 0, 0, 0 -> 2 of 8 lists; t: p1 1, 0, 0, 0 and p2 0 (one confirmation) -> 1 of 5
    assert {a: c[a]["selected_per_list"] for a in c} == {"s": 0.25, "t": 0.2, "c": 1.0}
    assert {a: (c[a]["selections"], c[a]["selections_undone"]) for a in c} == {"s": (2, 0), "t": (1, 0), "c": (5, 1)}
    assert {a: (c[a]["rounds_without_change"], c[a]["rounds"]) for a in c} == {"s": (3, 6), "t": (0, 4), "c": (1, 3)}
    assert {a: c[a]["minutes_per_finished_block"] for a in c} == {"s": 3.5, "t": 5.0, "c": 6.0}
    # the chart of selected places: one series per approach, from the selections (clicks)
    rd = _get(app, "/sae_steering/fetch-results/g1")["approaches"]["rank_distribution"]
    assert {a: rd[a]["rank_counts"] for a in rd} == {"s": {"2": 1, "3": 1}, "t": {"7": 1}, "c": {"1": 3, "2": 2}}


def test_each_approach_card_shows_its_own_control(study):
    app, _ = study
    r = _get(app, "/sae_steering/fetch-results/g1")
    cards = r["approaches"]["modality_breakdown"]
    vals = {a: {m: {x["key"]: x["value"] for x in mod["metrics"]} for m, mod in card["modalities"].items()}
            for a, card in cards.items()}
    assert vals["s"] == {
        "sliders": {"sliders_moved": 3, "sliders_moved_per_participant": 1.5, "searches": 1, "search_concepts_moved": 1},
        "reset": {"reset_count": 1}}
    assert vals["t"] == {
        "text": {"text_applied": 3, "text_applied_per_participant": 1.5, "text_found_nothing": 1, "requests_removed": 1},
        "reset": {"reset_count": 0}}
    # C: marks that acted (more 1, less 2 over 3 requests), one request without a mark, one mark removed
    assert vals["c"] == {
        "examples": {"c_requests": 3, "c_more_per_participant": 1.0, "c_less_per_participant": 2.0,
                     "c_more_per_round": 0.3333, "c_less_per_round": 0.6667, "c_without_marks": 1, "marks_removed": 1},
        "reset": {"reset_count": 0}}
    assert {a: card["participations"] for a, card in cards.items()} == {"s": 2, "t": 2, "c": 1}
    labels = [x["label"] for card in cards.values() for mod in card["modalities"].values() for x in mod["metrics"]]
    for word in ("Example events", "Prompt→cluster matches", "Adjustments", "Reset events", "Mean |Δ|"):
        assert word not in labels


def test_modalities_tab_concepts(study):
    app, _ = study
    r = _get(app, "/sae_steering/fetch-results/g1")
    sliders = r["modalities"]["slider_movement"]["s"]["clusters"]
    assert sorted((x["cluster_label"], x["n"], x["mean_abs_delta"]) for x in sliders) == [
        ("Concept 1", 1, 0.5), ("Concept 2", 1, 0.25), ("Concept 3", 1, 1.0)]
    concepts = r["approaches"]["concepts"]
    # T: three requests found something; "Concept 3" holds two units (0.8 + 0.2 per request)
    assert concepts["t"] == {"kind": "codes", "rows": [
        {"label": "Concept 3", "n": 3, "mean_weight": 1.0}, {"label": "Concept 9", "n": 3, "mean_weight": -0.5}]}
    # C: two requests with marks have a code
    assert concepts["c"] == {"kind": "codes", "rows": [
        {"label": "Concept 7", "n": 2, "mean_weight": 0.6}, {"label": "Concept 2", "n": 2, "mean_weight": -0.4}]}


# ---- the Questionnaires tab ----------------------------------------------------------------------------------------


def test_questionnaires_are_grouped_by_approach_and_the_ranks_mapped_back(study):
    app, _ = study
    q = _get(app, "/sae_steering/fetch-results/g1")["questionnaires"]
    groups = {g["approach_id"]: g for g in q.values()}
    assert set(groups) == {"s", "t", "c", None}
    # s: participant 1 (e1 3, attention 5 = fail) and participant 2 (e1 7, attention 3 = pass)
    assert groups["s"]["responses"] == 2 and groups["s"]["approach_name"] == "Sliders + concept search"
    assert groups["s"]["fields"]["e1_easy_to_use"]["mean"] == 5.0
    assert (groups["s"]["attention_passed"], groups["s"]["attention_total"]) == (1, 2)
    assert groups["c"]["fields"]["e1_easy_to_use"]["mean"] == 5.0 and groups["t"]["fields"]["e1_easy_to_use"]["mean"] == 6.0
    assert all(g["approach_index"] is None for g in groups.values())  # a position is not a property of the group
    final = groups[None]["fields"]
    assert not any(k.startswith("r1_preference_") for k in final)  # per-letter answers mean nothing across people
    assert final["r1_preference → c (Clicks (more / less like this))"] == {
        "kind": "rank", "n": 1, "mean": 1.0, "ranked_first": 1}
    assert final["r4_easier → s (Sliders + concept search)"]["mean"] == 3.0
    assert final["know_author"]["counts"] == {"no": 1}


# ---- the Participants tab ------------------------------------------------------------------------------------------


def test_participants_table_order_status_attention(study):
    app, (p1, p2, _) = study
    rows = {r["participation_id"]: r for r in _get(app, "/sae_steering/fetch-results/g1")["participants_table"]}
    assert set(rows) == {p1, p2}
    assert [(o["approach_id"], o["label"]) for o in rows[p1]["approach_order"]] == [("c", "A"), ("s", "B"), ("t", "C")]
    assert rows[p1]["effective_order"] == ["Clicks (more / less like this)", "Sliders + concept search", "Text only"]
    assert [o["approach_id"] for o in rows[p2]["approach_order"]] == ["s", "t", "c"]
    assert (rows[p1]["status"], rows[p2]["status"]) == ("completed", "in_progress")
    assert rows[p1]["attention_checks"] == {"passed": 2, "total": 3}
    assert rows[p2]["attention_checks"] == {"passed": 1, "total": 1}
    assert rows[p2]["prolific"]["pid"] == "a" * 24 and rows[p1]["prolific"]["pid"] is None


# ---- the Journey of one participant --------------------------------------------------------------------------------


def test_journey_lists_every_step_in_order(study):
    app, (p1, p2, _) = study
    j = _get(app, "/sae_steering/journey/%d" % p1)
    assert [o["approach_id"] for o in j["participant"]["order"]] == ["c", "s", "t"]
    blocks = {a["approach_id"]: a for a in j["summary"]["approaches"]}
    assert (blocks["c"]["lists"], blocks["c"]["c_more"], blocks["c"]["c_less"], blocks["c"]["c_requests"]) == (4, 1, 2, 3)
    assert (blocks["s"]["sliders_moved"], blocks["s"]["searches"], blocks["s"]["resets"]) == (2, 1, 1)
    assert (blocks["t"]["text_applied"], blocks["t"]["text_found_nothing"], blocks["t"]["requests_removed"]) == (2, 1, 1)
    summaries = [t["summary"] for t in j["timeline"]]
    head = summaries[:12]
    assert head[0].startswith("- · joined")
    assert head[1].startswith("- · order assigned: approaches [2, 0, 1]")
    assert head[2].startswith("- · finished movie picking: [100301, 100303, 100305]")
    assert head[3].startswith("- · block started: c (examples)")
    assert head[4] == "R1 · stated goal: 'my goal C'"
    assert head[5].startswith("R1 · list shown: list 1 — [100000, 100001,")
    assert head[6] == "R1 · selected movie: 100000 — place 1 in the list"
    assert head[8] == "R1 · confirmed selection: [100000, 100001] — 2 selected in the block"
    assert head[9] == "R1 · marked movie: more like this: 100002 — place 3; was 0; 1 marks now"
    assert any(s.startswith("final · list shown: final list") for s in summaries)
    assert any(s.startswith("R1 · Get Recommendations — slider changes sent cluster_1 +0.50, cluster_2 -0.25") for s in summaries)
    assert any(s.startswith("R1 · text request applied (button): 'more comedy' — clauses + 'more comedy'; SAE code "
                            "{unit_3 'Concept 3' 0.8000") for s in summaries)
    assert "R1 · text request found nothing (enter): 'please' — the request in force stays" in summaries
    assert "R2 · text request removed (remove)" in summaries
    seqs = [t["seq"] for t in j["timeline"]]
    assert seqs == sorted(seqs)  # server events only here: the time order is the sequence order
    j2 = _get(app, "/sae_steering/journey/%d" % p2)
    assert j2["summary"]["finished"] is False
    assert [a["finished"] for a in j2["summary"]["approaches"]] == [True, False]
    assert j2["timeline"][-1]["summary"].startswith("R2 · list shown: list 2")


# ---- the event log carries what the journey needs (additions of 2026-11-28) ----------------------------------------


def test_lists_carry_their_number_and_text_requests_their_bars(study):
    app, (p1, _, _) = study
    lists = StudyEvent.query.filter_by(participation_id=p1, type="recommendations-shown", approach_index=0).order_by(
        StudyEvent.seq).all()
    assert [(e.iteration, e.payload["list_number"]) for e in lists] == [(1, 1), (1, 2), (2, 3), (3, 4)]
    text = StudyEvent.query.filter_by(participation_id=p1, type="text-steering-parsed").order_by(StudyEvent.seq).all()
    assert text[0].payload["shown"] == [{"id": "unit_3", "label": "Concept 3", "coef": 1.0, "atoms": ["unit_3", "unit_4"]},
                                        {"id": "unit_9", "label": "Concept 9", "coef": -0.5, "atoms": ["unit_9"]}]
    assert "shown" not in text[1].payload  # found nothing: no bars


def test_the_anonymised_export_reconstructs_the_same_steps(study, tmp_path):
    """scripts/reconstruct_journey.py's function on the export = the journey (free text withheld)."""
    app, (p1, _, _) = study
    from server.plugins.steering.results import steps

    files = export_mod.build_export("g1")
    buf = io.BytesIO(export_mod.zip_bytes(files))
    path = tmp_path / "export_test.zip"
    path.write_bytes(buf.getvalue())
    exported = steps.load_export(path)
    assert len(exported) == 2  # the test participation is not exported
    from_db = steps.steps(steps.events_of_participation(p1))
    code = next(c for c, evs in exported.items() if any(e["type"] == "final-questionnaire" for e in evs))
    from_export = steps.steps(exported[code])
    assert [(s["seq"], s["action"]) for s in from_export] == [(s["seq"], s["action"]) for s in from_db]
    goal = [s for s in from_export if s["action"] == "stated goal"]
    assert goal and all(s["object"] == repr(steps.WITHHELD) for s in goal)
    marks = [(s["object"], s["value"]) for s in from_export if s["action"].startswith("marked movie")]
    assert marks == [(s["object"], s["value"]) for s in from_db if s["action"].startswith("marked movie")]


def test_the_page_says_what_the_numbers_are():
    html = (REPO / "server/plugins/steering/templates/sae_steering_results.html").read_text(encoding="utf-8")
    for gone in ("Mean iterations", "Mean abs adjustment", "Mean adjustment events", "Mean slider changes",
                 "P${i + 1}: ", ">In Progress<", "Likes vs. neutrals", "Approach #${"):
        assert gone not in html, gone
    for shown in ("Lists per finished block", "Selected per list", "Rounds without change", "Minutes per finished block",
                  "Finished with data missing", "Write errors, all studies (1 h)", "Not finished", "Concepts the "):
        assert shown in html, shown
