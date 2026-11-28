"""Three export bugs of the 2026-11-28 audit, fixed and pinned. Runs without torch:

    python -m pytest --noconftest tests/plugins/steering/test_export_fixes_2026_11_28.py

1. A block's summary (approach-complete: final_liked_count, final_liked_movie_ids; sae_approach_run) is the selection
   confirmed last in the block, the final list's included (before: only Get Recommendations stored it, so a
   participant who selected only on the final list counted 0 and the analysis would exclude them).
2. The order stored at the start (study-started, sae_study_run) is the participant's order on both entry channels
   (before: always 0, 1, 2).
3. Every download leaves out the test and withdrawn participations (before: the CSV bundle and the raw events JSON
   held them).
"""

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

from server.platform.eventlog import routes as eventlog_routes  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.persistence.models import SaeApproachRun, SaeStudyRun  # noqa: E402
from server.plugins.steering.service import audit, completeness  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.flow_env import Loader, adjust, client_for, make_flow, post, show_first_list  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
CONF = json.loads((REPO / "qa/configs/study_s_t_c.json").read_text(encoding="utf-8"))


# ---- 1. the block's summary is the selection confirmed last ------------------------------------------------------


@pytest.fixture()
def flow(tmp_path, monkeypatch):
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, CONF)
    from server.platform.participant_flow import routes as flow_routes

    app.register_blueprint(flow_routes.bp)
    client = client_for(app, pid, phase=0, order=[0, 1, 2])
    yield app, pid, calls, client
    from tests.plugins.steering.flow_env import close

    close(ctx)


def _block(client, calls, selections_per_list):
    """One block: a confirmation per list (the page sends every movie selected so far), Get Recommendations after the
    first three, then the next phase. ``selections_per_list``: places (1-based) selected on lists 1..4."""
    selected = []
    shown = show_first_list(client, calls)
    for k, places in enumerate(selections_per_list, start=1):
        selected += [shown[p - 1] for p in places]
        assert post(client, "/sae_steering/approve-preferences", {"liked_movies": list(selected)}).status_code == 200
        if k <= 3:
            shown = [r["movie_id"] for r in adjust(client, liked=selected)["recommendations"]]
    assert client.get("/sae_steering/next-phase").status_code == 302
    return selected


def _summary(pid):
    e = StudyEvent.query.filter_by(participation_id=pid, type="approach-complete").order_by(StudyEvent.seq.desc()).first()
    run = SaeApproachRun.query.filter_by(participation_id=pid, approach_index=0).first()
    return e.payload, run.final_liked_count


def test_a_block_with_selections_only_on_the_final_list_reports_them(flow):
    app, pid, calls, client = flow
    selected = _block(client, calls, [[], [], [], [2, 5]])
    payload, column = _summary(pid)
    assert payload["final_liked_count"] == 2 == column  # was 0: the analysis would have excluded the participant
    assert payload["final_liked_movie_ids"] == sorted(selected)


def test_a_normal_block_reports_every_selection_the_final_lists_included(flow):
    app, pid, calls, client = flow
    selected = _block(client, calls, [[1], [1], [3], [1]])
    payload, column = _summary(pid)
    assert payload["final_liked_count"] == 4 == column  # was 3: the final list's selection was missing
    assert payload["final_liked_movie_ids"] == sorted(selected)
    last = StudyEvent.query.filter_by(participation_id=pid, type="preferences-approved").order_by(StudyEvent.seq.desc()).first()
    assert sorted(last.payload["liked_movies"]) == payload["final_liked_movie_ids"]


# ---- 2. the order stored at the start is the participant's order, on both channels ---------------------------------


@pytest.fixture()
def joining(tmp_path, monkeypatch):
    app = make_app(tmp_path, settings=CONF)
    from server.platform.participant_flow import routes as flow_routes
    from server.plugins.steering.plugin import bp as steering_bp
    from server.plugins.utils import data_loading

    app.jinja_env.globals["csrf_token"] = lambda: "tok"
    app.register_blueprint(steering_bp)
    app.register_blueprint(flow_routes.bp)
    monkeypatch.setattr(data_loading, "load_ml_dataset", lambda *a, **kw: Loader())
    monkeypatch.setattr(audit, "load_ml_dataset", lambda *a, **kw: Loader())
    with app.app_context():
        yield app
        db.session.remove()


@pytest.mark.parametrize("params", [{}, {"PROLIFIC_PID": "b" * 24, "STUDY_ID": "st", "SESSION_ID": "se"}])
def test_the_order_stored_at_the_start_is_the_participants_order(joining, params):
    app = joining
    client = app.test_client()
    query = "&".join("%s=%s" % kv for kv in {"guid": "g1", **params}.items())
    client.get("/sae_steering/join?" + query)
    with client.session_transaction() as s:
        pid = s["participation_id"]
        s["approach_order"], s["approach_labels"] = [2, 0, 1], ["B", "C", "A"]  # an order that is not 0, 1, 2
        s.pop("approach_order_logged", None)
    assert client.get("/sae_steering/study-intro").status_code == 200  # the intro logs the order
    assert client.get("/sae_steering/show-features?selectedMovies=1,3,5").status_code == 302  # block 1 starts
    names = [CONF["models"][i]["name"] for i in (2, 0, 1)]
    run = SaeStudyRun.query.filter_by(participation_id=pid).one()
    assert (run.approach_order, run.effective_order) == ([2, 0, 1], names)  # was [0, 1, 2] for everyone
    events = {e.type: e for e in StudyEvent.query.filter_by(participation_id=pid).order_by(StudyEvent.seq)}
    assert events["study-started"].payload["approach_order"] == [2, 0, 1]
    assert events["study-started"].payload["effective_order"] == names
    assert events["study-started"].payload["channel"] == ("prolific" if params else "direct")
    assert events["approach-order-assigned"].payload["approach_order"] == [2, 0, 1]
    assert events["approach-started"].approach_id == "c"  # the first block run is the order's first


# ---- 3. no download holds a test or a withdrawn participation ------------------------------------------------------


@pytest.fixture()
def three(tmp_path, monkeypatch):
    """One normal, one test and one withdrawn participation, each with a run, a list, a pick and a questionnaire."""
    app = make_app(tmp_path, settings=CONF)
    from flask_login import LoginManager

    from server.platform.persistence.base_models import User
    from server.plugins.steering.plugin import bp as steering_bp

    lm = LoginManager(app)
    lm.user_loader(lambda uid: db.session.get(User, uid))
    app.register_blueprint(steering_bp)
    app.register_blueprint(eventlog_routes.bp)
    eventlog_routes.register_completeness_provider("sae_steering", completeness.check_study)
    monkeypatch.setattr(audit, "load_ml_dataset", lambda *a, **kw: Loader())
    with app.app_context():
        pids = {}
        for kind in ("normal", "test", "withdrawn"):
            pid = add_participation("u-%s" % kind)
            p = db.session.get(Participation, pid)
            p.participant_email = "%s@example.org" % kind
            p.extra_data = json.dumps({"channel": "direct", **({kind: True} if kind != "normal" else {})})
            db.session.commit()
            with app.test_request_context("/"):
                from flask import session

                session.update({"participation_id": pid, "user_study_id": 1, "approach_order": [0, 1, 2],
                                "approach_labels": ["A", "B", "C"], "current_phase": 0})
                audit.record_recommendation_set(
                    [{"movie_idx": 100001, "title": "Movie", "metadata": "Drama"}], participation_id=pid,
                    approach_index=0, iteration=1, list_id="recs-single", steering_mode="sliders", debug_payload={})
                audit.record_elicitation_pick(100003, "select", participation_id=pid, selected_count=1)
                audit.record_questionnaire_response("approach", {"e1_easy_to_use": "4", "p_attention_check": "2"},
                                                    participation_id=pid, approach_index=0,
                                                    questionnaire_file="sae_interface_study_block_questionnaire.html")
            pids[kind] = pid
        client = app.test_client()
        with client.session_transaction() as s:
            s["_user_id"] = "admin@example.com"  # make_app's administrator
            s["_fresh"] = True
        yield app, client, pids
        db.session.remove()


def _zip(resp):
    assert resp.status_code == 200, resp.get_data(as_text=True)[:300]
    return zipfile.ZipFile(io.BytesIO(resp.get_data()))


def _csv_rows(z, name):
    import csv

    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))


def test_the_csv_bundle_leaves_out_test_and_withdrawn(three):
    app, client, pids = three
    z = _zip(client.get("/sae_steering/export-csv/g1"))
    for name in z.namelist():
        rows = _csv_rows(z, name)
        if rows and "participation_id" in rows[0]:
            assert {r["participation_id"] for r in rows} == {str(pids["normal"])}, name
    assert len(_csv_rows(z, "sae_recommendation_item.csv")) == 1  # the child table follows its parent
    # the columns are unchanged
    assert list(_csv_rows(z, "sae_study_run.csv")[0]) == [
        "id", "participation_id", "user_study_id", "study_guid", "approach_order", "effective_order", "started_at",
        "finished_at", "status"]


def test_the_raw_events_json_leaves_out_test_and_withdrawn(three):
    app, client, pids = three
    body = client.get("/sae_steering/export-raw/g1").get_json()
    assert [p["participation_id"] for p in body["participants"]] == [pids["normal"]]
    assert (body["participants_total"], body["participants_completed"]) == (1, 0)
    assert set(body) == {"study_guid", "study_id", "study_config", "exported_at", "schema", "participants_total",
                         "participants_completed", "participants"}  # the keys are unchanged
    assert "test@example.org" not in json.dumps(body) and "withdrawn@example.org" not in json.dumps(body)


def test_the_analytics_json_leaves_out_test_and_withdrawn(three):
    app, client, pids = three
    body = client.get("/sae_steering/fetch-results/g1").get_json()
    assert [p["participation_id"] for p in body["participants_table"]] == [pids["normal"]]
    assert body["sample"]["participants_total"] == 1
    assert sum(g["responses"] for g in body["questionnaires"].values()) == 1
    assert body["approaches"]["conditions"]["s"]["lists"] == 1


@pytest.mark.parametrize("raw", [False, True])
def test_the_anonymised_and_the_admin_export_leave_out_test_and_withdrawn_and_count_them(three, raw):
    app, client, pids = three
    z = _zip(client.get("/eventlog/admin/export/g1" + ("?raw=1" if raw else "")))
    manifest = json.loads(z.read("manifest.json"))
    assert manifest["left_out"] == {"test": 1, "withdrawn": 1}
    assert len(_csv_rows(z, "participants.csv")) == 1
    codes = {json.loads(line)["participant_code"] for line in z.read("events.jsonl").decode().splitlines() if line}
    assert len(codes) == 1
    if raw:  # the admin export keeps the identifiers of the one participation it holds
        row = _csv_rows(z, "participants.csv")[0]
        assert row["participation_id"] == str(pids["normal"]) and row["participant_email"] == "normal@example.org"
    blob = b"".join(z.read(n) for n in z.namelist())
    assert b"test@example.org" not in blob and b"withdrawn@example.org" not in blob


def test_the_page_says_what_each_download_holds():
    html = (REPO / "server/plugins/steering/templates/sae_steering_results.html").read_text(encoding="utf-8")
    assert "Every download leaves out the test and withdrawn participations" in html
    assert "Export raw with identifiers (admin)" in html
    assert "left out of every count and export." not in html  # the old sentence claimed it before it was true
