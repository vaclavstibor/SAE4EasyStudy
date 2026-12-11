"""Completeness check, live counters, admin status route and CLI.

Runs without torch/tensorflow:
    python -m pytest --noconftest tests/plugins/steering/test_completeness_and_monitor.py
"""

import datetime
import json
import os
import subprocess
import sys
import types

import pytest

try:
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog import monitor, outbox  # noqa: E402
from server.platform.eventlog import routes as eventlog_routes  # noqa: E402
from server.platform.eventlog.models import StudyCompleteness, StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import audit, completeness  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.test_audit_eventlog import SETTINGS  # noqa: E402

# the earlier page (no selection on the starting list): the rules of these tests; the every_list rules are tested in
# test_study_ui_backend.py
CONF = dict(SETTINGS, num_iterations=2, questionnaire_file="final.html", phase_questionnaire_file="phase.html",
            selection_scope="legacy")


def _full_events(conf=CONF):
    """A complete sequential two-approach participation, as event dicts."""
    ev = []

    def add(t, **kw):
        ev.append(dict(type=t, approach_index=kw.get("approach_index"), iteration=kw.get("iteration")))

    add("study-started")
    add("approach-order-assigned")
    add("elicitation-completed")
    for ai in (0, 1):
        add("approach-started", approach_index=ai)
        for k in (1, 2):
            add("recommendations-shown", approach_index=ai, iteration=k)
        add("approach-complete", approach_index=ai)
        add("approach-questionnaire", approach_index=ai)
    add("final-questionnaire")
    add("study-complete")
    for i, e in enumerate(ev, start=1):
        e["seq"] = i
    return ev


def _events_with_lists(conf, lists, early=None):
    """A complete two-block participation whose block ``ai`` shows the lists of iterations 1..lists[ai]; ``early``:
    {block: rounds_used} for blocks finished early."""
    ev = []

    def add(t, **kw):
        ev.append(dict(type=t, approach_index=kw.get("approach_index"), iteration=kw.get("iteration"), **(
            {"rounds_used": kw["rounds_used"]} if "rounds_used" in kw else {})))

    add("study-started")
    add("approach-order-assigned")
    add("elicitation-completed")
    for ai in (0, 1):
        add("approach-started", approach_index=ai)
        for k in range(1, lists[ai] + 1):
            add("recommendations-shown", approach_index=ai, iteration=k)
        if early and ai in early:
            add("block-finished-early", approach_index=ai, iteration=early[ai] + 1, rounds_used=early[ai])
        add("approach-complete", approach_index=ai)
        add("approach-questionnaire", approach_index=ai)
    add("final-questionnaire")
    add("study-complete")
    for i, e in enumerate(ev, start=1):
        e["seq"] = i
    return ev


def test_a_block_finished_early_owes_only_the_lists_of_its_requests():
    """2026-12-01: finishing at round 2 means one list request (iteration 1); the block's later lists are not missing."""
    conf = dict(CONF, num_iterations=3)
    assert completeness.evaluate(conf, _events_with_lists(conf, (3, 3)))["complete"]
    short = completeness.evaluate(conf, _events_with_lists(conf, (1, 3)))
    assert short["missing"] == ["approach 0 iteration 2: recommendations-shown", "approach 0 iteration 3: recommendations-shown"]
    assert completeness.evaluate(conf, _events_with_lists(conf, (1, 3), early={0: 1}))["complete"]
    # a lost list is still missing: finished at round 3 (two requests) but only iteration 1 was logged
    lost = completeness.evaluate(conf, _events_with_lists(conf, (1, 3), early={0: 2}))
    assert lost["missing"] == ["approach 0 iteration 2: recommendations-shown"]


def test_evaluate_complete_participation():
    v = completeness.evaluate(CONF, _full_events())
    assert v["complete"] and v["missing"] == []


@pytest.mark.parametrize(
    "drop, expected",
    [
        (lambda e: e["type"] == "elicitation-completed", "elicitation-completed"),
        (lambda e: e["type"] == "recommendations-shown" and e["approach_index"] == 1 and e["iteration"] == 2,
         "approach 1 iteration 2: recommendations-shown"),
        (lambda e: e["type"] == "approach-questionnaire" and e["approach_index"] == 0, "approach 0: approach-questionnaire"),
        (lambda e: e["type"] == "final-questionnaire", "final-questionnaire"),
        (lambda e: e["type"] == "study-complete", "study-complete"),
        (lambda e: e["type"] == "approach-complete" and e["approach_index"] == 1, "approach 1: approach-complete"),
    ],
)
def test_evaluate_reports_each_missing_piece(drop, expected):
    events = [e for e in _full_events() if not drop(e)]
    for i, e in enumerate(events, start=1):  # keep seq gap-free to isolate the rule
        e["seq"] = i
    v = completeness.evaluate(CONF, events)
    assert not v["complete"] and expected in v["missing"]


def test_evaluate_detects_lost_writes_by_sequence_gap_and_pending_outbox():
    events = _full_events()
    del events[4]
    v = completeness.evaluate(CONF, events)
    assert any("gaps" in m for m in v["missing"])
    v2 = completeness.evaluate(CONF, _full_events(), pending_in_outbox=2)
    assert not v2["complete"] and "outbox" in v2["missing"][0]


def test_side_by_side_expects_both_columns_in_one_phase():
    conf = dict(CONF, comparison_mode="side_by_side")
    ev = [e for e in _full_events() if e.get("approach_index") != 1 or e["type"] in ("approach-started", "recommendations-shown")]
    for i, e in enumerate(ev, start=1):
        e["seq"] = i
    assert completeness.evaluate(conf, ev)["complete"]


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path, settings=CONF)
    app.register_blueprint(eventlog_routes.bp)
    eventlog_routes.register_completeness_provider("sae_steering", completeness.check_study)
    with app.test_request_context("/"):
        yield app
        db.session.remove()


def test_check_runs_after_participation_and_is_stored_and_logged(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    audit.complete_study_run(pid)  # runs the check
    row = db.session.get(StudyCompleteness, pid)
    assert row is not None and row.complete is False
    assert "elicitation-completed" in row.missing
    types_ = [e.type for e in StudyEvent.query.filter_by(participation_id=pid).order_by(StudyEvent.seq)]
    assert types_[-1] == "completeness-checked"
    # the check event itself keeps the sequence gap-free
    again = completeness.check_participation(pid, persist=False)
    assert not any("gaps" in m for m in again["missing"])


def test_a_failing_check_does_not_block_the_participant(app, monkeypatch):
    pid = add_participation()
    monkeypatch.setattr(completeness, "check_participation", lambda *a, **k: 1 / 0)
    audit.complete_study_run(pid)  # must not raise
    assert db.session.get(Participation, pid).time_finished is not None
    assert outbox.count_errors(datetime.datetime(2000, 1, 1)) == 1


def test_monitor_counts_events_errors_and_incomplete(app):
    p1 = add_participation("a")
    add_participation("b")
    audit.record_global_reset(participation_id=p1, approach_index=0, iteration=1)
    audit.complete_study_run(p1)
    outbox.note_error("OperationalError", "locked", 1)
    snap = monitor.snapshot()
    assert snap["events_last_minute"] >= 4 and snap["events_total"] == snap["events_last_minute"]
    assert snap["write_errors_last_hour"] == 1
    assert snap["finished"] == 1 and snap["in_progress"] == 1 and snap["incomplete_finished"] == 1
    old = monitor.snapshot(now=datetime.datetime.utcnow() + datetime.timedelta(hours=4))
    assert old["abandoned"] == 1 and old["events_last_minute"] == 0


def test_admin_status_route_lists_incomplete_participations(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    audit.complete_study_run(pid)
    from server.platform.persistence.base_models import User

    client = app.test_client()
    from flask_login import LoginManager

    lm = LoginManager(app)

    @lm.user_loader
    def load(uid):
        return db.session.get(User, uid)

    with client.session_transaction() as s:
        s["_user_id"] = "admin@example.com"
        s["_fresh"] = True
    r = client.get("/eventlog/admin/status/g1")
    assert r.status_code == 200
    body = r.json
    assert body["incomplete_participations"] == 1
    assert body["participants"][0]["missing"]
    assert client.get("/eventlog/admin/status/nope").status_code == 404
    export = client.get("/eventlog/admin/export/g1")
    assert export.status_code == 200 and export.mimetype == "application/zip"
    assert client.get("/eventlog/admin/export/g1?raw=1").status_code == 200  # admin user
    import flask

    flask.g.pop("_login_user", None)  # the test's outer app context caches the logged-in user
    anon = app.test_client()
    assert anon.get("/eventlog/admin/status/g1").status_code in (302, 401)


def test_cli_completeness_status_and_export(app, tmp_path):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    audit.complete_study_run(pid)
    db.session.remove()
    db_file = str(tmp_path / "test.sqlite")
    env = dict(os.environ, DATABASE_URL="sqlite:///" + db_file, EVENT_OUTBOX_PATH=str(tmp_path / "ob" / "e.jsonl"))
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    # the stub for imdb is only needed when the real package is absent
    code = (
        "import sys,types\n"
        "try:\n import imdb\nexcept ImportError:\n m=types.ModuleType('imdb'); m.Cinemagoer=object; sys.modules['imdb']=m\n"
        "from server.scripts.eventlog import main\nsys.exit(main(sys.argv[1:]))\n"
    )

    def run(*args):
        return subprocess.run([sys.executable, "-c", code] + list(args), env=env, cwd=root, capture_output=True, text=True)

    r = run("completeness", "--guid", "g1", "--recheck", "--fail-on-incomplete")
    assert r.returncode == 1 and "INCOMPLETE" in r.stdout and "1 incomplete" in r.stdout
    s = run("status")
    assert s.returncode == 0 and json.loads(s.stdout)["participations"] == 1
    out = tmp_path / "x.zip"
    e = run("export", "--guid", "g1", "--out", str(out))
    assert e.returncode == 0 and out.exists(), e.stderr
