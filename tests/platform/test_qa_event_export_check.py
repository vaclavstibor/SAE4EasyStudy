"""The assertions of ``qa/walkthrough.py --check-events`` run on a real export.

Runs without torch/tensorflow:  python -m pytest --noconftest tests/platform/test_qa_event_export_check.py
The walkthrough itself (Playwright, full app) is Mac-only; see qa/README.md.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

try:
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog import build_envelope, export, ingest  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import audit, export_spec  # noqa: E402,F401
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.test_audit_eventlog import SETTINGS  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "check_event_export", Path(__file__).resolve().parents[2] / "qa" / "check_event_export.py"
)
check_event_export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_event_export)


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path, settings=SETTINGS)
    with app.test_request_context("/"):
        yield app
        db.session.remove()


def _client(pid, type_, payload, i):
    return build_envelope(type_, payload, participation_id=pid, event_id="c%d" % i, source="client", client_seq=i)


def test_check_export_accepts_client_events_and_flags_the_missing_flow(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    ingest(
        [
            _client(pid, "page.lifecycle", {"state": "load", "path": "/x"}, 1),
            _client(pid, "ui.click", {"control": "button"}, 2),
            _client(pid, "net.request", {"request_id": "r1", "method": "GET", "path": "/a"}, 3),
            _client(pid, "net.response", {"request_id": "r1", "ok": True, "duration_ms": 5}, 4),
        ]
    )
    counts, problems = check_event_export.check_export(
        export.zip_bytes(export.build_export("g1")), approaches=2, iterations=2
    )
    assert counts["ui.click"] == 1
    joined = " | ".join(problems)
    # what the browser produced is fine ...
    for fine in ("ui.click", "page.lifecycle", "net.request", "seq gap-free", "event_id unique", "outbox"):
        assert fine not in joined, joined
    # ... and the unfinished study flow is reported
    assert "study-complete" in joined and "elicitation-completed" in joined and "complete" in joined


def test_check_export_flags_missing_browser_events(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    _, problems = check_event_export.check_export(
        export.zip_bytes(export.build_export("g1")), approaches=1, iterations=1
    )
    assert any(p.startswith("ui.click") for p in problems)
