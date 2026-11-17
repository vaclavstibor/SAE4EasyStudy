"""Anonymised, versioned export and the generated data dictionary.

Runs without torch/tensorflow:  python -m pytest --noconftest tests/platform/test_eventlog_export.py
"""

import io
import json
import sys
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog import export  # noqa: E402
from server.platform.eventlog.dictionary import render  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import audit, export_spec  # noqa: E402,F401
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.test_audit_eventlog import SETTINGS  # noqa: E402

SECRET_EMAIL = "prolific-pid-5f1a9c@example.com"
SECRET_UUID = "uuid-very-secret-1234"
SECRET_QUERY = "less horror, I live at 12 Nowhere Street"
SECRET_COMMENT = "my name is Jane Doe and I loved it a lot really"


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path, settings=SETTINGS)
    with app.test_request_context("/"):
        yield app
        db.session.remove()


def _populate():
    pid = add_participation(SECRET_UUID)
    p = db.session.get(Participation, pid)
    p.participant_email = SECRET_EMAIL
    p.extra_data = json.dumps(
        {"PROLIFIC_PID": SECRET_EMAIL, "PROLIFIC_SESSION_ID": "sess-xyz-77", "assignment_slot": 0,
         "approach_order": [0, 1], "approach_labels": ["B", "A"]}
    )
    db.session.commit()
    resolved = SimpleNamespace(
        features=[{"id": "c1", "label": "Horror", "weight": -0.5, "match_score": 0.8}],
        adjustments={"c1": -0.5},
        metadata={"segments": [], "text_evidence": None},
    )
    audit.record_text_steering(
        SECRET_QUERY, resolved, participation_id=pid, approach_index=0,
        active_model={"steering_mode": "both"}, iteration=1,
    )
    audit.record_questionnaire_response(
        "approach", {"q_likert": "5", "q_choice": "Agree", "comment": SECRET_COMMENT},
        participation_id=pid, approach_index=0, questionnaire_file="x.html",
    )
    audit.complete_study_run(pid)
    return pid


def _read(files):
    return {name: data.decode("utf-8") for name, data in files.items()}


def test_anonymised_export_has_no_identifiers_and_no_mapping(app):
    pid = _populate()
    files = _read(export.build_export("g1"))
    blob = "\n".join(files.values())
    for secret in (SECRET_EMAIL, SECRET_UUID, "PROLIFIC", "sess-xyz-77"):
        assert secret not in blob, secret
    assert files["participants.csv"].splitlines()[1].startswith("P-")
    assert "participation_id" not in files["participants.csv"].splitlines()[0]
    # the row id is replaced by the code in every table that carries it
    for name in ("sae_steering_event.csv", "sae_text_steering_query.csv", "sae_study_run.csv"):
        header = files[name].splitlines()[0].split(",")
        idx = header.index("participation_id")
        assert files[name].splitlines()[1].split(",")[idx].startswith("P-")
    # no file maps code <-> identity: codes appear, but never next to the real id/uuid/email
    assert "mapping" not in blob.lower().replace("the mapping is never", "")


def test_codes_are_random_per_export_and_stable_with_a_key(app):
    _populate()
    a = _read(export.build_export("g1"))["participants.csv"].splitlines()[1].split(",")[0]
    b = _read(export.build_export("g1"))["participants.csv"].splitlines()[1].split(",")[0]
    assert a != b
    k1 = _read(export.build_export("g1", code_key="secret-key"))["participants.csv"].splitlines()[1].split(",")[0]
    k2 = _read(export.build_export("g1", code_key="secret-key"))["participants.csv"].splitlines()[1].split(",")[0]
    assert k1 == k2 and k1 != a


def test_free_text_is_withheld_unless_reviewed(app):
    _populate()
    anon = _read(export.build_export("g1"))
    blob = "\n".join(anon.values())
    assert SECRET_QUERY not in blob and "Nowhere" not in blob and "Jane Doe" not in blob
    assert export.WITHHELD in blob
    events = [json.loads(l) for l in anon["events.jsonl"].splitlines()]
    q = [e for e in events if e["type"] == "text-steering-parsed"][0]
    assert q["payload"]["query"] == export.WITHHELD
    assert q["payload"]["cluster_adjustments"] == {"c1": -0.5}  # the analysis data stays
    ans = [e for e in events if e["type"] == "approach-questionnaire"][0]["payload"]["answers"]
    assert ans["q_likert"] == "5" and ans["q_choice"] == "Agree" and ans["comment"] == export.WITHHELD
    assert "raw_payload" not in anon["sae_steering_event.csv"].splitlines()[0]
    reviewed = _read(export.build_export("g1", include_free_text=True))
    assert SECRET_QUERY in "\n".join(reviewed.values())
    assert SECRET_EMAIL not in "\n".join(reviewed.values())  # still anonymised


def test_raw_export_keeps_identifiers_for_the_admin(app):
    _populate()
    raw = _read(export.build_export("g1", anonymise=False))
    assert SECRET_EMAIL in raw["participants.csv"] and SECRET_UUID in raw["participants.csv"]
    assert SECRET_QUERY in "\n".join(raw.values())
    assert json.loads(raw["manifest.json"])["anonymised"] is False


def test_manifest_is_versioned_and_counts_match(app):
    _populate()
    files = export.build_export("g1")
    m = json.loads(files["manifest.json"])
    assert m["export_version"] == export.EXPORT_VERSION == 1
    assert m["anonymised"] is True and m["free_text"] == "withheld"
    n_events = len(files["events.jsonl"].decode().splitlines())
    assert m["row_counts"]["events"] == n_events == sum(m["event_counts_by_type"].values())
    assert m["event_schema_versions"]["text-steering-parsed"] == 1
    assert m["columns"]["events.csv"][0] == "participant_code"
    zf = zipfile.ZipFile(io.BytesIO(export.zip_bytes(files)))
    assert "manifest.json" in zf.namelist() and "events.csv" in zf.namelist()


def test_events_are_complete_and_ordered_per_participant(app):
    _populate()
    events = [json.loads(l) for l in export.build_export("g1")["events.jsonl"].decode().splitlines()]
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) == list(range(1, len(seqs) + 1))
    types_seen = [e["type"] for e in events]
    assert {"study-started", "approach-started", "text-steering-parsed", "approach-questionnaire", "study-complete"} <= set(types_seen)


def test_export_of_unknown_study(app):
    with pytest.raises(LookupError):
        export.build_export("nope")


def test_committed_data_dictionary_is_up_to_date_and_lists_every_event_type(app):
    from server.platform.eventlog import schema

    text = render()
    path = Path(__file__).resolve().parents[2] / "docs" / "data-dictionary.md"
    assert path.read_text(encoding="utf-8") == text, (
        "docs/data-dictionary.md is stale: python -m server.scripts.eventlog dictionary --out docs/data-dictionary.md"
    )
    for etype in schema.all_types():
        assert "`%s`" % etype.name in text
        for name in etype.fields:
            assert "| `%s` |" % name in text
    assert "**yes**" in text  # free-text fields are flagged
