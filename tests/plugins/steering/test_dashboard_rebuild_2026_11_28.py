"""The study dashboard and the participant page (rebuild of 2026-11-28 to docs/plan-2026-11-26/ui_mockups/).

- what the participants answered is not sent while the study is open (the dashboard's endpoint, the journey's JSON,
  the participant page's data) and is sent once it is closed; the downloads keep it at any time;
- "Participants needed" (the create form): nothing is stored when it is empty (a preset equals its file), a whole
  number when it is set; the dashboard reads it;
- "In the study right now" lists the right people in the right place for a small fixed data set;
- the participant page's download holds only that participant's rows of the anonymised export.

The answers' data set is the audited one of test_results_dashboard_truth.py (its ``study`` fixture). Runs without
torch (the suite's uv command, qa/README.md).
"""

import csv
import datetime
import io
import json
import zipfile

import pytest

from server.platform.eventlog import export as export_mod  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation, UserStudy  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from tests._minimal_app import make_app  # noqa: E402
from tests.plugins.steering.test_every_approach_renders_its_control import (  # noqa: E402
    FORM_SRC, _run_form_js, needs_node)
from tests.plugins.steering.test_results_dashboard_truth import CONF, study  # noqa: E402,F401  (the fixture)


def _json(app, url):
    r = app.test_client().get(url)
    assert r.status_code == 200, (url, r.status_code, r.get_data(as_text=True)[:300])
    return r.get_json(), r.get_data(as_text=True)


def _set_active(active):
    """In the fixture's app context (its session is the one the requests use)."""
    s = UserStudy.query.filter_by(guid="g1").first()
    s.active = active
    db.session.commit()


# ---- the answers: withheld while open, sent when closed ------------------------------------------------------------


def test_the_dashboard_endpoint_withholds_the_answers_while_the_study_is_open(study):
    app, (p1, p2, p3) = study
    data, body = _json(app, "/sae_steering/dashboard-data/g1")
    assert data["answers_shown"] is False and "not shown while the study is open" in data["answers_note"]
    # no summary of any questionnaire field, no ranking by approach
    assert data["questionnaires"] and all("fields" not in g for g in data["questionnaires"].values())
    assert "ranks" not in data["approaches"]
    for answer in ("e1_easy_to_use", "p2a_control", "know_author", "25-34", "r1_preference", "mean_rank", "ranked_first"):
        assert answer not in body, answer
    # who answered stays: the responses and the attention checks of each questionnaire
    groups = {g["approach_id"]: g for g in data["questionnaires"].values()}
    assert groups["s"]["responses"] == 2 and (groups["s"]["attention_passed"], groups["s"]["attention_total"]) == (1, 2)
    progress = {(r["kind"], r["approach_id"]): r for r in data["questionnaire_progress"]}
    # s: both reached and answered it; t: participant 2 left inside T (did not reach it); the final page: participant 1
    assert {k: (r["reached"], r["answered"], r["missing"]) for k, r in progress.items()} == {
        ("approach", "s"): (2, 2, 0), ("approach", "t"): (1, 1, 0), ("approach", "c"): (1, 1, 0),
        ("final", None): (1, 1, 0)}
    # the behaviour stays: every figure of the cards as the audited endpoint gives it
    full, _ = _json(app, "/sae_steering/fetch-results/g1")
    assert data["approaches"]["conditions"] == full["approaches"]["conditions"]
    assert data["approaches"]["concepts"] == full["approaches"]["concepts"]
    assert data["approaches"]["rank_distribution"] == full["approaches"]["rank_distribution"]
    # the analytics download (fetch-results) keeps the answers at any time
    assert any("fields" in g for g in full["questionnaires"].values()) and full["approaches"]["ranks"]


def test_the_dashboard_endpoint_sends_the_answers_once_the_study_is_closed(study):
    app, _ = study
    _set_active(False)
    data, _ = _json(app, "/sae_steering/dashboard-data/g1")
    full, _ = _json(app, "/sae_steering/fetch-results/g1")
    assert data["answers_shown"] is True and "answers_note" not in data
    assert {k: g["fields"] for k, g in data["questionnaires"].items()} == {
        k: g["fields"] for k, g in full["questionnaires"].items()}
    assert data["approaches"]["ranks"] == full["approaches"]["ranks"]
    # reopened: withheld again
    _set_active(True)
    assert _json(app, "/sae_steering/dashboard-data/g1")[0]["answers_shown"] is False


def test_the_participant_views_withhold_the_answers_while_open(study):
    app, (p1, _, _) = study
    from server.plugins.steering.results import participant_view
    from server.plugins.steering.study_config import normalize_study_config

    j, body = _json(app, "/sae_steering/journey/%d" % p1)
    assert all(r["answers"] == {} and r["answers_withheld"] for r in j["questionnaire_responses"])
    assert "e1_easy_to_use=" not in body and "know_author" not in body and "25-34" not in body
    assert [t["summary"] for t in j["timeline"] if t["type"] == "final-questionnaire"] == [
        "- · final page — answers shown when the study is closed"]
    # the typed texts stay: the researcher who may open the study sees goals and requests
    assert "my goal C" in body and "more comedy" in body
    with app.app_context():
        part = db.session.get(Participation, p1)
        conf = normalize_study_config(CONF)
        study_row = UserStudy.query.filter_by(guid="g1").first()
        shown = participant_view.build(part, study_row, conf, answers_shown=False)
        words = json.dumps(shown, default=str)
        assert "e1_easy_to_use" not in words and "25-34" not in words and "my goal C" in words
        q = [s for s in shown["steps"] if s["text"].startswith(("Questionnaire:", "Final questions:"))]
        assert len(q) == 4 and all(s["detail"] == "answers are shown here when the study is closed" for s in q)
        assert q[1]["text"] == "Questionnaire: 3 answered · attention check failed"  # passed or not stays
        closed = json.dumps(participant_view.build(part, study_row, conf, answers_shown=True), default=str)
        assert "e1_easy_to_use 3" in closed and "overall: Examples 1st, Sliders 2nd, Text 3rd" in closed
    _set_active(False)
    j, body = _json(app, "/sae_steering/journey/%d" % p1)
    assert "e1_easy_to_use=" in body and any(r["answers"] for r in j["questionnaire_responses"])


# ---- the participant page: every step, by part, and where an unfinished participant stopped ---------------------


def test_the_participant_page_has_every_step_grouped_by_part(study):
    app, (p1, p2, _) = study
    from server.plugins.steering.results import participant_view
    from server.plugins.steering.study_config import normalize_study_config

    with app.app_context():
        conf = normalize_study_config(CONF)
        study_row = UserStudy.query.filter_by(guid="g1").first()
        j1 = app.test_client().get("/sae_steering/journey/%d" % p1).get_json()
        v1 = participant_view.build(db.session.get(Participation, p1), study_row, conf, answers_shown=False)
        assert [s["seq"] for s in v1["steps"]] == [t["seq"] for t in j1["timeline"]]
        parts = [s["text"] for s in v1["steps"] if s["kind"] == "part"]
        assert parts == ["Part 1 of 3: Approach A = Examples", "Part 2 of 3: Approach B = Sliders",
                         "Part 3 of 3: Approach C = Text"]
        assert v1["status"]["text"] == "Finished" and v1["where"] is None
        assert v1["facts"]["order"] == "Examples → Sliders → Text"
        assert v1["facts"]["labels"] == "A = Examples · B = Sliders · C = Text"
        assert v1["facts"]["attention"] == "2 of 3 checks passed" and v1["facts"]["log"].endswith("complete")
        lists = [s for s in v1["steps"] if s["text"].startswith(("Round 1: list 1", "Final list shown"))]
        assert lists[0]["movies"]["count"] == 20 and len(lists[0]["movies"]["first"]) == 3
        assert len(lists[0]["movies"]["rest"]) == 17  # a long list collapses to a count and the first few
        assert any(s["text"] == "Applied the text request “more comedy”" for s in v1["steps"])
        # participant 2 left inside T: the page says where they stopped (two hours ago: still "in the study")
        v2 = participant_view.build(db.session.get(Participation, p2), study_row, conf, answers_shown=False)
        assert v2["steps"][-1]["kind"] == "stop" and v2["where"]["text"] == "Part 2 of 3 · Text · round 2"
        assert v2["steps"][-1]["text"] == "In the study now: Part 2 of 3 · Text · round 2"


# ---- the participant's download ---------------------------------------------------------------------------------


def _rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))


def test_the_participants_download_holds_only_that_participant(study):
    app, (p1, p2, p3) = study
    from server.plugins.steering.service.study_monitor import code_key, code_of

    r = app.test_client().get("/sae_steering/results/participant/%d/events" % p1)
    assert r.status_code == 200 and r.headers["Content-Disposition"].startswith("attachment; filename=participant_P-")
    z = zipfile.ZipFile(io.BytesIO(r.get_data()))
    with app.app_context():
        code = code_of(db.session.get(Participation, p1))
        n_events = StudyEvent.query.filter_by(participation_id=p1).count()
        full = export_mod.build_export("g1", anonymise=True, code_key=code_key())
    events = _rows(z, "events.csv")
    assert {e["participant_code"] for e in events} == {code} and len(events) == n_events
    assert [p["participant_code"] for p in _rows(z, "participants.csv")] == [code]
    # exactly that participant's rows of the anonymised export (the same key gives the same code and rows)
    zfull = {name: full[name] for name in full}
    for name in z.namelist():
        if name == "manifest.json":
            continue
        mine = _rows(z, name)
        theirs = list(csv.DictReader(io.StringIO(zfull[name].decode("utf-8"))))
        if mine and "participant_code" in mine[0]:
            assert mine == [row for row in theirs if row["participant_code"] == code], name
        elif mine and "participation_id" in mine[0]:
            assert {row["participation_id"] for row in mine} == {code}, name
    # free text stays withheld, and nobody else is in it
    blob = b"".join(z.read(n) for n in z.namelist())
    assert b"my goal C" not in blob and b"more comedy" not in blob and b"a" * 24 not in blob
    assert b"goal" in blob  # the goal event is there, its text withheld
    # a test (or withdrawn) participation is in no download
    assert app.test_client().get("/sae_steering/results/participant/%d/events" % p3).status_code == 409


def test_the_code_on_the_page_is_the_anonymised_exports_code_under_export_code_key(study, monkeypatch):
    app, (p1, p2, _) = study
    from server.plugins.steering.service.study_monitor import code_of

    monkeypatch.setenv("EXPORT_CODE_KEY", "a stable key")
    with app.app_context():
        files = export_mod.build_export("g1")  # the default anonymised export, codes from EXPORT_CODE_KEY
        exported = {r["participant_code"] for r in csv.DictReader(io.StringIO(files["participants.csv"].decode()))}
        assert {code_of(db.session.get(Participation, p)) for p in (p1, p2)} == exported


# ---- "in the study right now" -----------------------------------------------------------------------------------


NOW = datetime.datetime(2026, 12, 10, 14, 0, 0)


def _person(study_id, key, minutes_ago, events, finished=False, extra=None, order=(1, 0, 2)):
    """A participation of the study with its server events (``events``: (type, approach_index) pairs, one second
    apart, the last one ``key`` seconds before NOW)."""
    joined = NOW - datetime.timedelta(minutes=minutes_ago)
    data = {"channel": "direct", "participant_code": "K7Q-M2X-%03d" % key, "approach_order": list(order),
            "approach_labels": ["B", "A", "C"]}
    data.update(extra or {})
    p = Participation(user_study_id=study_id, time_joined=joined, uuid="u-%d" % key, language="en",
                      time_finished=NOW if finished else None, extra_data=json.dumps(data))
    db.session.add(p)
    db.session.flush()
    for i, (typ, idx) in enumerate(events):
        db.session.add(StudyEvent(event_id="e-%d-%d" % (key, i), participation_id=p.id, study_id=study_id,
                                  approach_index=idx, seq=i + 1, type=typ, source="server", payload={},
                                  server_ts=NOW - datetime.timedelta(seconds=key + len(events) - 1 - i)))
    db.session.commit()
    return p.id


def _block(idx, lists, complete=False, questionnaire=False):
    out = [("approach-started", idx), ("goal-text", idx)] + [("recommendations-shown", idx)] * lists
    if complete:
        out.append(("approach-complete", idx))
    if questionnaire:
        out.append(("approach-questionnaire", idx))
    return out


def test_in_the_study_right_now_lists_the_right_people_in_the_right_place(tmp_path):
    from server.plugins.steering.service import study_monitor as sm

    app = make_app(tmp_path, settings=CONF)  # models s, t, c; the order (1, 0, 2) is Text, Sliders, Examples
    with app.app_context():
        sid = UserStudy.query.filter_by(guid="g1").first().id
        start = [("study-started", None), ("approach-order-assigned", None)]
        done = _block(0, 4, True, True) + _block(1, 4, True, True)
        people = {
            "consent": _person(sid, 5, 1, start),
            "picking": _person(sid, 7, 2, start + [("consent-given", None), ("elicitation-pick", None)]),
            "round 2": _person(sid, 12, 17, start + [("elicitation-completed", None)] + _block(0, 4, True, True)
                               + _block(1, 2)),
            "final list": _person(sid, 48, 9, start + [("elicitation-completed", None)] + _block(0, 4)),
            "questionnaire": _person(sid, 120, 29, start + [("elicitation-completed", None)] + done
                                     + _block(2, 4, True)),
            "final questions": _person(sid, 30, 31, start + done + _block(2, 4, True, True)),
            "finished": _person(sid, 9, 30, start + done + _block(2, 4, True, True) + [("study-complete", None)],
                                finished=True),
            "left": _person(sid, 3, 4 * 60, start + _block(0, 2)),
            "test": _person(sid, 4, 5, start + _block(0, 1), extra={"test": True}),
        }
        d = sm.study_monitor("g1", now=NOW)
    live = {r["participation_id"]: r for r in d["live"]}
    name = {pid: key for key, pid in people.items()}
    assert {name[pid] for pid in live} == {"consent", "picking", "round 2", "final list", "questionnaire",
                                            "final questions"}
    assert d["totals"]["in_progress"] == len(live) and d["totals"]["abandoned"] == 1 and d["totals"]["test"] == 1
    where = {name[pid]: (r["where"]["text"], r["where"]["lists_on"]) for pid, r in live.items()}
    assert where == {
        "consent": ("Consent page", None),
        "picking": ("Picking movies", None),
        "round 2": ("Part 2 of 3 · Sliders · round 2", 2),
        "final list": ("Part 1 of 3 · Text · final list", 4),
        "questionnaire": ("Part 3 of 3 · Examples · questionnaire", None),
        "final questions": ("Final questions", None),
    }
    r = live[people["round 2"]]
    assert r["order"] == ["Text", "Sliders", "Examples"] and r["channel"] == "direct"
    assert r["minutes"] == 17 and r["last_action_s"] == 12
    assert all(x["code"].startswith("P-") and len(x["code"]) == 12 for x in live.values())
    assert "K7Q-M2X" not in json.dumps(d["live"])  # the page's code, not the direct code or a Prolific ID
    assert [f["participation_id"] for f in d["flagged"]] == [people["test"]] and d["flagged"][0]["code"].startswith("P-")


def test_where_now_without_a_goal_page_and_without_block_questionnaires():
    from server.plugins.steering.service.study_monitor import where_now

    conf = {"models": [{"id": "s", "steering_mode": "sliders"}, {"id": "t", "steering_mode": "text"}],
            "num_iterations": 3}
    ev = lambda *pairs: [{"type": t, "approach_index": i} for t, i in pairs]  # noqa: E731
    assert where_now(ev(("approach-started", 0)), conf, [1, 0])["text"] == "Part 1 of 2 · Text · first list"
    assert where_now(ev(("approach-started", 0), ("approach-complete", 0)), conf, [1, 0])["text"] == \
        "Part 2 of 2 · Sliders · first list"
    assert where_now(ev(("approach-started", 1), ("approach-complete", 1)), conf, [1, 0])["text"] == "Final questions"


# ---- "Participants needed" -------------------------------------------------------------------------------------


def test_the_form_has_the_participants_needed_field_in_name_and_recruitment():
    # the group "Recruitment and timing" (every design has it)
    section = FORM_SRC[FORM_SRC.index('id="recruitment-card"'):FORM_SRC.index('id="group-advanced"')]
    assert 'id="study-name"' in section and 'id="prolific-code"' in section
    assert 'id="participants-needed"' in section and "Participants needed" in section
    assert "It never closes the study." in section
    assert "participants_needed: document.getElementById('participants-needed').value.trim()" in FORM_SRC


@needs_node
@pytest.mark.parametrize("preset_id", ["three-way-study", "interface-study"])
def test_participants_needed_is_stored_only_when_set(preset_id):
    from server.plugins.steering.study_presets import load_study_presets

    preset = {p["id"]: p for p in load_study_presets()}[preset_id]
    values = ["", "  ", "60", " 12 ", "0", "-3", "abc", "1.5", "1e3"]
    sent = _run_form_js("const preset = %s; console.log(JSON.stringify(%s.map(v => presetStudyConfig(preset, "
                        "{prolific_code: '', study_name: '', participants_needed: v}))))"
                        % (json.dumps(preset), json.dumps(values)))
    stored = [conf.get("participants_needed") for conf in sent]
    assert stored == [None, None, 60, 12, None, None, None, None, None]
    for conf, value in zip(sent, values):
        conf.pop("participants_needed", None)
        assert conf == preset["config"], value  # nothing else changes; empty: the preset's file exactly
    # the custom design: the same rule
    custom = _run_form_js("console.log(JSON.stringify(customStudyConfig(BASE, defaultForm(BASE), "
                          "{participants_needed: '40'})))")
    assert custom["participants_needed"] == 40


def test_the_dashboard_reads_participants_needed(tmp_path):
    from server.plugins.steering.routes.results.views import study_head

    app = make_app(tmp_path, settings=dict(CONF, participants_needed=60))
    with app.test_request_context("/"):
        s = UserStudy.query.filter_by(guid="g1").first()
        head = study_head(s)
        assert head["participants_needed"] == 60 and head["status"]["text"] == "Open"
        assert head["design"] == "3 approaches: sliders, text, examples"
        for bad in (None, "", "x", 0, -5):
            conf = dict(CONF)
            if bad is not None:
                conf["participants_needed"] = bad
            s.settings = json.dumps(conf)
            assert study_head(s)["participants_needed"] is None, bad
        s.active = False
        assert study_head(s)["status"]["text"] == "Closed"
        s.initialized, s.initialization_error = False, "Traceback\nRuntimeError: no model"
        head = study_head(s)
        assert head["status"]["text"] == "Error" and head["error_line"] == "RuntimeError: no model" and not head["ready"]
