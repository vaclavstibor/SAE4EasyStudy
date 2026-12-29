"""Admin: preview as participant, slot fill by order and channel, incomplete participations, test / withdrawn flags
(service/study_monitor.py; app session 2026-11-19, step 4).

Runs without torch:  python -m pytest --noconftest tests/plugins/steering/test_study_monitor.py
"""

import datetime
import json
import sys
import types

import pytest

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog import export as export_mod  # noqa: E402
from server.platform.eventlog import monitor  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.persistence.models import SaeOrderSlot  # noqa: E402
from server.plugins.steering.service import participation as part  # noqa: E402
from server.plugins.steering.service import study_monitor as sm  # noqa: E402
from tests._minimal_app import make_app  # noqa: E402

SETTINGS = {
    "dataset": "ml-32m-filtered",
    "models": [
        {"id": "s", "name": "S", "base": "elsa", "sae": "TopKSAE-1024", "enabled_modalities": ["sliders", "reset"]},
        {"id": "t", "name": "T", "base": "elsa", "sae": "TopKSAE-1024", "enabled_modalities": ["text", "reset"]},
    ],
    "comparison_mode": "sequential",
    "enable_comparison": True,
    "randomize_approach_order": True,
}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    app = make_app(tmp_path, settings=SETTINGS)
    from server.platform.participant_flow import routes as flow_routes
    from server.plugins.steering.plugin import bp as steering_bp

    app.jinja_env.globals["csrf_token"] = lambda: "tok"
    app.config["LOGIN_DISABLED"] = True  # the admin routes' login_required (the auth itself is tested below)
    from flask_login import LoginManager

    LoginManager(app).user_loader(lambda user_id: None)  # nobody is logged in
    app.register_blueprint(steering_bp)
    app.register_blueprint(flow_routes.bp)
    with app.app_context():
        yield app
        db.session.remove()


def _join(app, **params):
    client = app.test_client()
    query = "&".join("%s=%s" % kv for kv in {"guid": "g1", **params}.items())
    client.get("/sae_steering/join?" + query)
    return client


def _assign_all():
    for p in Participation.query.order_by(Participation.id):
        part.assign_counterbalanced(p, 2)


def test_slot_fill_by_order_and_channel_and_the_incomplete_list(env):
    for params in ({}, {}, {"PROLIFIC_PID": "a" * 24}, {"PROLIFIC_PID": "b" * 24}, {}):
        _join(env, **params)
    _assign_all()
    parts = Participation.query.order_by(Participation.id).all()
    now = datetime.datetime.utcnow()
    parts[0].time_finished = now
    parts[2].time_finished = now
    parts[4].time_joined = now - datetime.timedelta(hours=4)  # abandoned
    db.session.commit()
    d = sm.study_monitor("g1", now=now)
    assert d["totals"] == {"started": 5, "completed": 2, "in_progress": 2, "abandoned": 1, "test": 0, "withdrawn": 0}
    assert sum(r["total"] for r in d["slots"]) == 5
    assert {r["order"] for r in d["slots"]} <= {"s → t", "t → s"}
    by_channel = {}
    for r in d["slots"]:
        by_channel[r["channel"]] = by_channel.get(r["channel"], 0) + r["total"]
    assert by_channel == {"direct": 3, "prolific": 2}
    assert sorted(r["participation_id"] for r in d["incomplete"]) == [parts[1].id, parts[3].id, parts[4].id]
    assert {r["status"] for r in d["incomplete"]} == {"in_progress", "abandoned"}
    assert [p["url"] for p in d["preview"]] == ["/sae_steering/join?guid=g1&preview=0", "/sae_steering/join?guid=g1&preview=1"]


def test_a_flag_leaves_every_count_and_export_and_frees_the_slot(env):
    for _ in range(3):
        _join(env)
    _assign_all()
    a, b, c = Participation.query.order_by(Participation.id).all()
    assert SaeOrderSlot.query.filter_by(participation_id=a.id).count() == 1
    sm.set_flag(a, "test", True)
    sm.set_flag(b, "withdrawn", True)
    assert SaeOrderSlot.query.filter_by(participation_id=a.id).count() == 0  # a real participant fills it
    d = sm.study_monitor("g1")
    assert d["totals"]["started"] == 1 and (d["totals"]["test"], d["totals"]["withdrawn"]) == (1, 1)
    assert sum(r["total"] for r in d["slots"]) == 1
    assert monitor.snapshot(1)["participations"] == 1
    files = export_mod.build_export("g1")
    assert len(files["participants.csv"].decode().strip().splitlines()[1:]) == 1
    assert json.loads(files["manifest.json"])["left_out"] == {"test": 1, "withdrawn": 1}
    assert sorted(sm.excluded_ids(1)) == sorted([a.id, b.id])
    sm.set_flag(a, "test", False)  # cleared again: counted again (the slot is not given back)
    assert sm.study_monitor("g1")["totals"]["started"] == 2
    with pytest.raises(ValueError):
        sm.set_flag(c, "other", True)


def test_the_flag_route(env):
    _join(env)
    (p,) = Participation.query.all()
    client = env.test_client()
    r = client.post(f"/sae_steering/participation/{p.id}/flag", data=json.dumps({"flag": "test"}),
                    content_type="application/json")
    assert r.get_json() == {"status": "ok", "participation_id": p.id, "flag": "test", "value": True}
    assert client.post(f"/sae_steering/participation/{p.id}/flag", data=json.dumps({"flag": "x"}),
                       content_type="application/json").status_code == 400
    assert client.post("/sae_steering/participation/999/flag", data=json.dumps({"flag": "test"}),
                       content_type="application/json").status_code == 404
    assert client.get("/sae_steering/study-monitor/g1").get_json()["totals"]["test"] == 1


def test_the_prolific_code_can_be_set_changed_and_cleared_after_creation(env):
    """Author, 2026-12-29: Prolific gives its code when the study is set up there, possibly after the direct
    participants started; only this one key of the stored settings changes, and the dashboard shows the field."""
    from server.platform.persistence.base_models import UserStudy
    from server.plugins.steering.service import channel

    def stored():
        db.session.expire_all()
        return json.loads(UserStudy.query.filter(UserStudy.guid == "g1").one().settings)

    client, url = env.test_client(), "/sae_steering/study/g1/prolific-code"
    before = stored()
    assert "prolific_code" not in before

    def post(code):
        return client.post(url, data=json.dumps({"prolific_code": code}), content_type="application/json")

    r = post("  C1AB2CD3 ")
    assert r.get_json() == {"status": "ok", "prolific_code": "C1AB2CD3",
                            "completion_url": channel.completion_url("C1AB2CD3")}
    assert stored() == {**before, "prolific_code": "C1AB2CD3"}  # nothing else of the settings moved
    assert post("my-own_code9").get_json()["prolific_code"] == "my-own_code9"  # changed
    for bad in ("two words", "a/b", "x" * 65, "ž"):
        assert post(bad).status_code == 400
    for body in ("[1]", "{}", '{"prolific_code": 7}', "not json"):  # a body without the string is refused too
        assert client.post(url, data=body, content_type="application/json").status_code == 400
    assert stored()["prolific_code"] == "my-own_code9"  # a refused value changes nothing
    assert post("").get_json() == {"status": "ok", "prolific_code": None, "completion_url": None}  # cleared
    assert stored() == before
    assert client.post("/sae_steering/study/nope/prolific-code", data=json.dumps({"prolific_code": "A1"}),
                       content_type="application/json").status_code == 404


def test_preview_starts_a_fresh_test_participation_with_the_approach_first(env, monkeypatch):
    from server.plugins.steering.routes import study

    client = _join(env)  # a real participation in this browser first
    monkeypatch.setattr(study, "_preview_requested", lambda: True)
    for first in (1, 0):
        client.get("/sae_steering/join?guid=g1&preview=%d" % first)
        p = Participation.query.order_by(Participation.id.desc()).first()
        extra = json.loads(p.extra_data)
        assert extra["test"] is True and extra["preview"] is True
        assert extra["approach_order"][0] == first and sorted(extra["approach_order"]) == [0, 1]
        with client.session_transaction() as s:
            assert s["participation_id"] == p.id and s["approach_order"][0] == first
    assert Participation.query.count() == 3  # each preview is a fresh participation
    assert SaeOrderSlot.query.count() == 0  # previews hold no order slot
    d = sm.study_monitor("g1")
    assert d["totals"]["test"] == 2 and d["totals"]["started"] == 1


def test_preview_needs_a_logged_in_admin(env):
    from server.plugins.steering.routes import study

    with env.test_request_context("/sae_steering/join?guid=g1&preview=0"):
        assert study._preview_requested() is False  # anonymous participant: the parameter is ignored
