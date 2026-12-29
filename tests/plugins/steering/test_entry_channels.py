"""Two entry paths, Prolific and direct (service/channel.py; app session 2026-11-19, step 2).

Runs without torch/tensorflow:
    python -m pytest --noconftest tests/plugins/steering/test_entry_channels.py
"""

import csv
import io
import json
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

from server.platform.eventlog import export as export_mod  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import audit, channel  # noqa: E402
from tests._minimal_app import make_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
BLOCK_Q = "sae_interface_study_block_questionnaire.html"
PID = "5a9d64f5f6dfdd0001eaa73d"
SETTINGS = {
    "dataset": "ml-32m-filtered",
    "models": [
        {"id": "s", "name": "Sliders and search", "base": "elsa", "sae": "TopKSAE-1024",
         "enabled_modalities": ["sliders", "reset"], "phase_questionnaire_file": BLOCK_Q},
        {"id": "t", "name": "Text only", "base": "elsa", "sae": "TopKSAE-1024",
         "enabled_modalities": ["text"], "phase_questionnaire_file": BLOCK_Q},
    ],
    "comparison_mode": "sequential",
    "enable_comparison": True,
    "randomize_approach_order": True,
    "num_iterations": 3,
    "prolific_code": "C0DE1234",
}
PROLIFIC_SENTENCES = (channel.CONSENT_COMPENSATION["prolific"], channel.CONSENT_WITHDRAWAL["prolific"])
# the direct path has no sentence on payment since 2026-12-29 (unpaid volunteers); only non-empty sentences are compared
DIRECT_SENTENCES = tuple(s for s in (channel.CONSENT_COMPENSATION["direct"], channel.CONSENT_WITHDRAWAL["direct"]) if s)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    app = make_app(tmp_path, settings=SETTINGS)
    from server.platform.participant_flow import routes as flow_routes
    from server.platform.shared import questionnaire_cache
    from server.plugins.steering.plugin import bp as steering_bp

    root = tmp_path / "root"
    shutil.copytree(ROOT / "server" / "static" / "questionnairs", root / "static" / "questionnairs")
    monkeypatch.setattr(questionnaire_cache, "get_abs_project_root_path", lambda: root)
    monkeypatch.setattr(flow_routes, "get_abs_project_root_path", lambda: root)
    app.jinja_env.globals["csrf_token"] = lambda: "tok"
    app.register_blueprint(steering_bp)
    app.register_blueprint(flow_routes.bp)
    with app.app_context():
        yield app
        db.session.remove()


def _join(client, **params):
    query = "&".join("%s=%s" % kv for kv in {"guid": "g1", **params}.items())
    return client.get("/sae_steering/join?" + query)


def _parts():
    return Participation.query.order_by(Participation.id).all()


def _extra(p):
    return json.loads(p.extra_data or "{}")


# ---- pure parts --------------------------------------------------------------------------------


def test_prolific_ids_are_read_and_validated():
    ids = channel.prolific_ids({"PROLIFIC_PID": PID, "STUDY_ID": "abc123", "SESSION_ID": "s1"})
    assert ids == {"pid": PID, "study_id": "abc123", "session_id": "s1"}
    assert channel.prolific_ids({}) is None
    assert channel.prolific_ids({"PROLIFIC_PID": "<script>"}) is None  # never stored
    assert channel.prolific_ids({"PROLIFIC_PID": PID, "STUDY_ID": "a b"})["study_id"] is None


def test_participant_codes_are_unambiguous_and_distinct():
    codes = {channel.new_participant_code() for _ in range(500)}
    assert len(codes) == 500
    assert all(channel.CODE_PATTERN.match(c) for c in codes)
    assert not any(ch in "".join(codes) for ch in "01OIL")


def test_completion_url_carries_the_code():
    assert channel.completion_url("C0DE1234") == "https://app.prolific.com/submissions/complete?cc=C0DE1234"
    assert channel.completion_url("a&b") == "https://app.prolific.com/submissions/complete?cc=a%26b"
    assert channel.completion_url("") is None and channel.completion_url(None) is None


def test_join_decision():
    class P:
        def __init__(self, id, finished):
            self.id, self.time_finished = id, finished

    assert channel.join_decision(None, 3) == "new"
    assert channel.join_decision(P(3, None), 3) == "resume"
    assert channel.join_decision(P(3, "t"), 4) == "already-completed"
    assert channel.join_decision(P(3, None), None) == "already-started"


def test_exactly_two_consent_sentences_differ_between_the_channels():
    src = (ROOT / "server/plugins/steering/templates/study_intro.html").read_text(encoding="utf-8")
    assert "{{ consent_compensation }}" in src and "{{ consent_withdrawal }}" in src
    # the Prolific wording is the approved one, now only in channel.py
    for sentence in PROLIFIC_SENTENCES:
        assert sentence not in src
    assert channel.CONSENT_COMPENSATION["prolific"].endswith("via the Prolific.com service.")
    assert channel.CONSENT_COMPENSATION["direct"] == ""  # unpaid volunteers: no sentence on payment
    assert "Prolific identifier" in channel.CONSENT_WITHDRAWAL["prolific"]
    assert "participant code" in channel.CONSENT_WITHDRAWAL["direct"]


# ---- the app ----------------------------------------------------------------------------------


def test_direct_entry_gets_a_code_shown_with_the_direct_consent(env):
    client = env.test_client()
    assert _join(client).status_code == 302
    (p,) = _parts()
    extra = _extra(p)
    assert extra["channel"] == "direct" and channel.CODE_PATTERN.match(extra["participant_code"])
    assert p.participant_email == "" and "PROLIFIC_PID" not in extra
    page = client.get("/sae_steering/study-intro").get_data(as_text=True)
    for sentence in DIRECT_SENTENCES:
        assert sentence in page
    for sentence in PROLIFIC_SENTENCES:
        assert sentence not in page
    assert 'id="participant-code"' in page and extra["participant_code"] in page


def test_prolific_entry_stores_the_ids_and_shows_the_prolific_consent(env):
    client = env.test_client()
    _join(client, PROLIFIC_PID=PID, STUDY_ID="st1", SESSION_ID="se1")
    (p,) = _parts()
    extra = _extra(p)
    assert extra["channel"] == "prolific" and p.participant_email == PID
    assert (extra["PROLIFIC_PID"], extra["PROLIFIC_STUDY_ID"], extra["PROLIFIC_SESSION_ID"]) == (PID, "st1", "se1")
    assert "participant_code" not in extra
    page = client.get("/sae_steering/study-intro").get_data(as_text=True)
    for sentence in PROLIFIC_SENTENCES:
        assert sentence in page
    for sentence in DIRECT_SENTENCES:
        assert sentence not in page
    assert 'id="participant-code"' not in page


def test_one_participation_per_prolific_id(env):
    first = env.test_client()
    _join(first, PROLIFIC_PID=PID)
    # the same browser reloads the link (with or without the ids): same participation, ids kept
    assert _join(first, PROLIFIC_PID=PID).status_code == 302
    assert _join(first).status_code == 302
    with first.session_transaction() as s:
        assert s["PROLIFIC_PID"] == PID and s["channel"] == "prolific"
    assert len(_parts()) == 1
    # another browser with the same PID: refused while the first is unfinished (returned / timed out / open)
    other = env.test_client()
    r = _join(other, PROLIFIC_PID=PID)
    assert r.status_code == 200 and 'id="refused-started"' in r.get_data(as_text=True)
    assert len(_parts()) == 1
    # after the first finished: refused with the way back to Prolific
    p = _parts()[0]
    import datetime

    p.time_finished = datetime.datetime.utcnow()
    db.session.commit()
    page = _join(env.test_client(), PROLIFIC_PID=PID).get_data(as_text=True)
    assert 'id="refused-completed"' in page and "submissions/complete?cc=C0DE1234" in page
    # another PID and a direct entry are new participations
    _join(env.test_client(), PROLIFIC_PID="b" * 24)
    _join(env.test_client())
    assert [channel.channel_of(p) for p in _parts()] == ["prolific", "prolific", "direct"]


def _finish_page(client):
    with client.session_transaction() as s:
        s["iteration"] = 3
    return client.get("/utils/finish").get_data(as_text=True)


def test_the_final_page_redirects_prolific_participants_with_the_code(env):
    client = env.test_client()
    _join(client, PROLIFIC_PID=PID)
    page = _finish_page(client)
    assert '"https://app.prolific.com/submissions/complete?cc=C0DE1234"' in page
    assert 'id="participant-code"' not in page


def test_the_final_page_shows_the_direct_participant_code(env):
    client = env.test_client()
    _join(client)
    code = _extra(_parts()[0])["participant_code"]
    page = _finish_page(client)
    assert 'id="participant-code"' in page and code in page
    # the page says what the code is for (the author, 2026-12-17): the consent text names it for a data-removal request
    assert '<p class="finish-code-note" id="participant-code-note">Keep this code if you later want your data removed.</p>' in page
    assert page.index('id="participant-code"') < page.index('id="participant-code-note"')
    assert "submissions/complete" not in page


def test_study_started_records_the_channel(env):
    for params in ({"PROLIFIC_PID": PID}, {}):
        _join(env.test_client(), **params)
    for p in _parts():
        audit.ensure_study_run(p.id)
    got = [
        StudyEvent.query.filter_by(participation_id=p.id, type="study-started").one().payload["channel"]
        for p in _parts()
    ]
    assert got == ["prolific", "direct"]


def _read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def test_the_export_has_the_channel_no_prolific_id_and_a_matching_id_map(env, tmp_path):
    for params in ({"PROLIFIC_PID": PID, "SESSION_ID": "se1"}, {}, {"PROLIFIC_PID": "c" * 24}):
        _join(env.test_client(), **params)
    for p in _parts():
        audit.ensure_study_run(p.id)
    direct_code = _extra(_parts()[1])["participant_code"]
    map_path = tmp_path / "private" / "id_map.csv"
    map_path.parent.mkdir()
    files = export_mod.build_export("g1", id_map_path=str(map_path))
    blob = b"".join(files.values())
    for secret in (PID.encode(), b"c" * 24, b"se1", direct_code.encode()):
        assert secret not in blob
    rows = _read_csv(files["participants.csv"])
    assert sorted(r["channel"] for r in rows) == ["direct", "prolific", "prolific"]
    assert {r["repeat_entry"] for r in rows} == {"false"}
    id_map = {r["participant_code"]: r for r in _read_csv(map_path.read_bytes())}
    assert set(id_map) == {r["participant_code"] for r in rows}
    by_pid = {r["prolific_pid"]: r for r in id_map.values() if r["prolific_pid"]}
    assert set(by_pid) == {PID, "c" * 24} and by_pid[PID]["prolific_session_id"] == "se1"
    (direct,) = [r for r in id_map.values() if r["channel"] == "direct"]
    assert direct["direct_code"] == direct_code
    for r in rows:  # the map's channel agrees with the export's
        assert id_map[r["participant_code"]]["channel"] == r["channel"]


def test_the_id_map_is_refused_inside_git_unless_ignored(env):
    inside = ROOT / "server" / "id_map_should_not_be_written.csv"
    with pytest.raises(ValueError, match="not ignored by git"):
        export_mod.build_export("g1", id_map_path=str(inside))
    assert not inside.exists()
    with pytest.raises(ValueError):
        export_mod.build_export("g1", anonymise=False, id_map_path="/tmp/x.csv")


def test_test_and_withdrawn_participations_are_left_out_of_the_export(env):
    for _ in range(3):
        _join(env.test_client())
    a, b, c = _parts()
    for p, flag in ((a, "test"), (b, "withdrawn")):
        extra = _extra(p)
        extra[flag] = True
        p.extra_data = json.dumps(extra)
    db.session.commit()
    for p in _parts():
        audit.ensure_study_run(p.id)
    files = export_mod.build_export("g1")
    assert len(_read_csv(files["participants.csv"])) == 1
    manifest = json.loads(files["manifest.json"])
    assert manifest["left_out"] == {"test": 1, "withdrawn": 1}
    assert len({r["participant_code"] for r in _read_csv(files["events.csv"])}) == 1


def test_a_repeat_entry_of_one_prolific_id_is_marked(env):
    _join(env.test_client(), PROLIFIC_PID=PID)
    # a second row for the same PID can only come from a race of two first joins; simulate it
    p = Participation(
        participant_email=PID, user_study_id=1, uuid="u-race", language="en",
        time_joined=_parts()[0].time_joined, extra_data=json.dumps({"channel": "prolific", "PROLIFIC_PID": PID}),
    )
    db.session.add(p)
    db.session.commit()
    rows = _read_csv(export_mod.build_export("g1")["participants.csv"])
    assert sorted(r["repeat_entry"] for r in rows) == ["false", "true"]
