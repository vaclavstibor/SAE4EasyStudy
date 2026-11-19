"""Item 7: block and total times in the export, so the exclusion rule can be computed.

Rule (docs/PLAN.md): exclude when total < 5 min or any block < 1 min.
Runs without torch/tensorflow:  python -m pytest --noconftest tests/platform/test_timing_export.py
"""

import csv
import datetime as dt
import io
import json
import sys
import types

import pytest

try:
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog import export  # noqa: E402
from server.platform.eventlog.models import StudyEvent  # noqa: E402
from server.platform.persistence.base_models import Participation  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import audit, export_spec  # noqa: E402,F401
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.test_audit_eventlog import SETTINGS  # noqa: E402

T0 = dt.datetime(2026, 11, 20, 10, 0, 0)


def ev(type_, minute, approach=None, iteration=None):
    return {"type": type_, "approach_index": approach, "iteration": iteration,
            "server_ts": T0 + dt.timedelta(seconds=minute)}


def test_block_seconds_runs_from_the_first_list_to_approach_complete():
    events = [
        ev("approach-started", 100, 0),           # goal page time is not part of the block
        ev("recommendations-shown", 130, 0, 1),
        ev("recommendations-shown", 200, 0, 2),
        ev("approach-complete", 430, 0),
        ev("approach-started", 600, 1),
        ev("recommendations-shown", 640, 1, 1),
        ev("approach-complete", 700, 1),
        ev("ui.click", 50),                        # not a block event
    ]
    assert export.block_seconds(events) == {0: 300.0, 1: 60.0}
    # without a logged list the block starts at approach-started; an unfinished block is None
    assert export.block_seconds([ev("approach-started", 10, 0), ev("approach-complete", 80, 0)]) == {0: 70.0}
    assert export.block_seconds([ev("recommendations-shown", 10, 0, 1)]) == {0: None}
    assert export.block_seconds([]) == {}


def test_time_exclusion_rule():
    ok = {0: 120.0, 1: 90.0}
    assert export.time_excluded(600, ok, 2) is False
    assert export.time_excluded(299.9, ok, 2) is True              # total < 5 min
    assert export.time_excluded(300, ok, 2) is False                # exactly 5 min stays
    assert export.time_excluded(600, {0: 59.9, 1: 90.0}, 2) is True  # a block < 1 min
    assert export.time_excluded(600, {0: 60.0, 1: 90.0}, 2) is False
    assert export.time_excluded(600, {0: 120.0}, 2) is None         # block 2 missing: undecided
    assert export.time_excluded(600, {0: 30.0}, 2) is True          # but already too fast
    assert export.time_excluded(None, ok, 2) is None                # did not finish


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path, settings=SETTINGS)
    with app.test_request_context("/"):
        yield app
        db.session.remove()


def _rows(rec_set_rows):
    return [{"movie_idx": i, "title": "M%d" % i, "metadata": "Drama"} for i in range(rec_set_rows)]


def _walk(uuid, block_seconds, total_seconds):
    """A participant who spent ``block_seconds`` in each of the two blocks."""
    pid = add_participation(uuid)
    for phase in (0, 1):
        audit.record_recommendation_set(_rows(2), participation_id=pid, approach_index=phase,
                                        iteration=1, list_id="recs-single", steering_mode="both",
                                        debug_payload={})
        audit.complete_approach_run(phase, participation_id=pid, summary={"iterations_used": 3})
    events = StudyEvent.query.filter_by(participation_id=pid).order_by(StudyEvent.seq).all()
    cursor = T0
    for e in events:  # first list of a block at `cursor`, its approach-complete block_seconds later
        if e.type == "recommendations-shown":
            e.server_ts = cursor
        elif e.type == "approach-complete":
            e.server_ts = cursor + dt.timedelta(seconds=block_seconds[e.approach_index])
            cursor = e.server_ts + dt.timedelta(seconds=5)
        else:
            e.server_ts = T0
    p = db.session.get(Participation, pid)
    p.time_joined, p.time_finished = T0, T0 + dt.timedelta(seconds=total_seconds)
    db.session.commit()
    return pid


def _participants(files):
    return list(csv.DictReader(io.StringIO(files["participants.csv"].decode())))


def test_export_has_block_times_and_the_exclusion_flag(app):
    _walk("u-fast-block", {0: 200, 1: 45}, 900)
    _walk("u-fast-total", {0: 100, 1: 100}, 240)
    _walk("u-ok", {0: 200, 1: 150}, 900)
    files = export.build_export("g1")
    assert "block_s" in files["participants.csv"].decode().splitlines()[0]
    by_blocks = {tuple(json.loads(r["block_s"])): r["time_excluded"] for r in _participants(files)}
    assert by_blocks == {(200.0, 45.0): "true", (100.0, 100.0): "true", (200.0, 150.0): "false"}
    cols = json.loads(files["manifest.json"])["columns"]["participants.csv"]
    assert cols.index("time_excluded") == cols.index("block_s") + 1


def test_every_boundary_event_exists_in_the_log_before_the_export(app):
    """Block start/end and the total come from events and timestamps that B0 already writes."""
    pid = _walk("u-events", {0: 70, 1: 80}, 700)
    types_ = [e.type for e in StudyEvent.query.filter_by(participation_id=pid)]
    for needed in ("study-started", "approach-started", "recommendations-shown", "approach-complete"):
        assert needed in types_
