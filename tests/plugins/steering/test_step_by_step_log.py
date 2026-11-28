"""The event log records each step the author listed (2026-11-28 additions, all additive): consent, every pick and
un-pick of the movie-picking page in order, the concept a slider change names in an anonymised export, and the
step reconstruction of scripts/reconstruct_journey.py. Runs without torch:

    python -m pytest --noconftest tests/plugins/steering/test_step_by_step_log.py
"""

import json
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

from server.platform.eventlog import build_envelope, export as export_mod, ingest  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.persistence.models import SaeElicitationPick  # noqa: E402
from server.plugins.steering.results import steps  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.flow_env import Loader  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
CONF = json.loads((REPO / "qa/configs/study_s_t_c.json").read_text(encoding="utf-8"))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    app = make_app(tmp_path, settings=CONF)
    from server.platform.participant_flow import routes as flow_routes
    from server.plugins.steering.plugin import bp as steering_bp
    from server.plugins.utils import data_loading

    app.register_blueprint(steering_bp)
    app.register_blueprint(flow_routes.bp)
    monkeypatch.setattr(data_loading, "load_ml_dataset", lambda *a, **kw: Loader())
    with app.app_context():
        pid = add_participation("u-steps")
        client = app.test_client()
        with client.session_transaction() as s:
            s.update({"participation_id": pid, "user_study_id": 1, "user_study_guid": "g1"})
        yield app, client, pid
        db.session.remove()


def _events(pid, kind):
    return [e.payload for e in StudyEvent.query.filter_by(participation_id=pid, type=kind).order_by(StudyEvent.seq)]


def _item(idx):
    return {"movie": {"idx": str(idx)}, "displayTitle": "Movie"}


def test_every_pick_and_unpick_of_the_movie_picking_page_is_logged_in_order(env):
    app, client, pid = env
    picks = [("selected-item", 5, [5]), ("selected-item", 7, [5, 7]), ("deselected-item", 5, [7])]
    for route, idx, now in picks:
        key = "selected_item" if route == "selected-item" else "deselected_item"
        r = client.post("/utils/" + route, data=json.dumps({key: _item(idx), "selected_items": [_item(i) for i in now]}),
                        content_type="application/json")
        assert r.status_code == 200
    logged = [{k: e[k] for k in ("movie_id", "action", "selected_count", "movie_index")}
              for e in _events(pid, "elicitation-pick")]
    assert logged == [
        {"movie_id": 100005, "action": "select", "selected_count": 1, "movie_index": 5},
        {"movie_id": 100007, "action": "select", "selected_count": 2, "movie_index": 7},
        {"movie_id": 100005, "action": "deselect", "selected_count": 1, "movie_index": 5},
    ]
    assert SaeElicitationPick.query.filter_by(participation_id=pid).count() == 3
    lines = [(s["action"], s["object"], s["value"]) for s in steps.steps(steps.events_of_participation(pid))]
    assert lines == [("picked movie", "100005", "1 picked"), ("picked movie", "100007", "2 picked"),
                     ("un-picked movie", "100005", "1 picked")]


def test_a_pick_without_a_participation_logs_nothing(env):
    app, _, pid = env
    anon = app.test_client()
    r = anon.post("/utils/selected-item", data=json.dumps({"selected_item": _item(3), "selected_items": []}),
                  content_type="application/json")
    assert r.status_code in (200, 204)
    assert StudyEvent.query.filter_by(type="elicitation-pick").count() == 0


def test_consent_is_logged_once_when_the_movie_picking_page_loads(env, monkeypatch):
    app, client, pid = env
    fake = types.ModuleType("server.plugins.utils.preference_elicitation")
    fake.load_data_2 = lambda movies: []
    monkeypatch.setitem(sys.modules, "server.plugins.utils.preference_elicitation", fake)
    assert client.get("/sae_steering/get-initial-data").status_code == 200
    assert client.get("/sae_steering/get-initial-data?impl=more").status_code == 200  # "load more" asks again
    assert _events(pid, "consent-given") == [{"page": "movie-picking"}]


def test_an_anonymised_export_keeps_the_concept_a_slider_change_names_but_withholds_a_text_undo(env):
    app, client, pid = env
    for payload in ({"action": "slider-change", "source": "slider", "feature_id": "cluster_441",
                     "label": "Barbie Animated Adventures", "trigger": "dblclick", "before": 0.6, "after": 0},
                    {"action": "undo", "source": "text", "before": "less horror", "after": "", "feature_id": None}):
        ingest([build_envelope("ui-event", payload, participation_id=pid, source="client", study_id=1)])
    files = export_mod.build_export("g1")
    rows = [json.loads(line) for line in files["events.jsonl"].decode().splitlines() if line.strip()]
    ui = [r["payload"] for r in rows if r["type"] == "ui-event"]
    assert ui[0] == {"action": "slider-change", "source": "slider", "feature_id": "cluster_441",
                     "label": "Barbie Animated Adventures", "trigger": "dblclick", "before": 0.6, "after": 0}
    assert ui[1]["before"] == export_mod.WITHHELD and ui[1]["after"] == ""  # the participant's words stay withheld


def test_the_reconstruction_script_prints_the_steps_of_an_export(env, tmp_path):
    app, client, pid = env
    client.post("/utils/selected-item", data=json.dumps({"selected_item": _item(9), "selected_items": [_item(9)]}),
                content_type="application/json")
    path = tmp_path / "export.zip"
    path.write_bytes(export_mod.zip_bytes(export_mod.build_export("g1")))
    out = subprocess.run([sys.executable, str(REPO / "scripts/reconstruct_journey.py"), str(path)],
                         capture_output=True, text=True, cwd=str(REPO), timeout=120)
    assert out.returncode == 0, out.stderr
    assert "picked movie | 100009 | 1 picked" in out.stdout
    assert out.stdout.splitlines()[0].startswith("participant P-")
