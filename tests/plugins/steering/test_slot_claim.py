"""Atomic order-slot claim: concurrent joins never share a slot.

Runs without torch/tensorflow:  python -m pytest --noconftest tests/plugins/steering/test_slot_claim.py
"""

import datetime
import json
import threading

import pytest

from server.platform.persistence.base_models import Participation
from server.platform.persistence.db import db
from server.plugins.steering.persistence.models import SaeOrderSlot
from server.plugins.steering.service import participation as part
from tests._minimal_app import add_participation, make_app


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path)
    with app.app_context():
        yield app
        db.session.remove()


def _slot(pid):
    p = db.session.get(Participation, pid)
    return json.loads(p.extra_data)["assignment_slot"]


def test_sequential_claims_fill_slots_in_order(app):
    ids = [add_participation("u%d" % i) for i in range(4)]
    for pid in ids:
        part.assign_counterbalanced(db.session.get(Participation, pid), 2)
    assert [_slot(i) for i in ids] == [0, 1, 2, 3]
    # idempotent: asking again returns the same assignment and takes no new slot
    again = part.assign_counterbalanced(db.session.get(Participation, ids[0]), 2)
    assert again[0] == json.loads(db.session.get(Participation, ids[0]).extra_data)["approach_order"]
    assert SaeOrderSlot.query.count() == 4


def test_concurrent_joins_never_take_the_same_slot(app):
    """Eight participants join at the same moment (as in a Prolific burst)."""
    ids = [add_participation("u%d" % i) for i in range(8)]
    errors = []
    barrier = threading.Barrier(len(ids))

    def join(pid):
        try:
            with app.app_context():
                p = db.session.get(Participation, pid)
                barrier.wait(timeout=10)
                part.assign_counterbalanced(p, 3)
                db.session.remove()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=join, args=(i,)) for i in ids]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    slots = sorted(_slot(i) for i in ids)
    assert slots == list(range(8))  # distinct and gap-free
    assert SaeOrderSlot.query.count() == 8


def test_dropout_slot_is_handed_on_once(app):
    old = add_participation("old")
    part.assign_counterbalanced(db.session.get(Participation, old), 2)
    p_old = db.session.get(Participation, old)
    p_old.time_joined = datetime.datetime.utcnow() - datetime.timedelta(hours=5)
    db.session.commit()
    new = add_participation("new")
    part.assign_counterbalanced(db.session.get(Participation, new), 2)
    assert _slot(new) == _slot(old) == 0
    assert json.loads(db.session.get(Participation, old).extra_data)["slot_released"] is True
    assert SaeOrderSlot.query.one().participation_id == new
    third = add_participation("third")
    part.assign_counterbalanced(db.session.get(Participation, third), 2)
    assert _slot(third) == 1


def test_older_database_without_claims_is_backfilled(app):
    a = add_participation("a")
    pa = db.session.get(Participation, a)
    pa.extra_data = json.dumps({"assignment_slot": 0, "approach_order": [0, 1], "approach_labels": ["A", "B"]})
    db.session.commit()
    b = add_participation("b")
    part.assign_counterbalanced(db.session.get(Participation, b), 2)
    assert _slot(b) == 1
