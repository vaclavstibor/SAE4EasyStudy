"""A-10: permuted-block order assignment and neutral-label mapping.

``test_assignment_*`` are pure (no Flask, no database). The last test goes through
the app factory and runs on the Mac.
"""

import importlib.util
import itertools
import json
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "assignment_under_test",
    Path(__file__).resolve().parents[3] / "server/plugins/steering/service/assignment.py",
)
A = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(A)

NOW = datetime(2026, 1, 1, 12, 0, 0)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_assignment_all_orders_is_k_factorial_distinct_permutations(k):
    orders = A.all_orders(k)
    assert len(orders) == math.factorial(k)
    assert len({tuple(o) for o in orders}) == len(orders)
    assert all(sorted(o) == list(range(k)) for o in orders)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_assignment_every_complete_block_uses_each_order_once(k):
    n = math.factorial(k)
    for block in range(3):
        got = [tuple(A.order_for_slot(k, "study-x", block * n + i)) for i in range(n)]
        assert sorted(got) == sorted(tuple(o) for o in A.all_orders(k))


def test_assignment_two_approaches_are_balanced_after_each_pair():
    for pair in range(10):
        got = sorted(tuple(A.order_for_slot(2, "s", 2 * pair + i)) for i in range(2))
        assert got == [(0, 1), (1, 0)]


def test_assignment_is_seeded_per_study_and_deterministic():
    seq = lambda seed: [A.order_for_slot(3, seed, s) for s in range(24)]  # noqa: E731
    assert seq("a") == seq("a")
    assert seq("a") != seq("b")
    # the block permutations differ across blocks (not the same block repeated)
    assert seq("a")[:6] != seq("a")[6:12] or seq("a")[6:12] != seq("a")[12:18]


def test_assignment_labels_are_a_bijection_independent_of_order():
    for k in (2, 3, 5):
        labels = A.label_mapping(k, "s", "p1")
        assert sorted(labels) == [chr(ord("A") + i) for i in range(k)]
        assert labels == A.label_mapping(k, "s", "p1")  # fixed per participant
    # all k! mappings occur across participants, and are not tied to the slot's order
    seen = Counter(tuple(A.label_mapping(3, "s", "p%d" % i)) for i in range(600))
    assert len(seen) == 6
    assert min(seen.values()) > 60
    pairs = Counter(
        (tuple(A.order_for_slot(2, "s", i)), tuple(A.label_mapping(2, "s", "p%d" % i)))
        for i in range(400)
    )
    assert len(pairs) == 4  # every (order, label map) combination occurs


def _rec(i, slot, finished=False, joined=NOW, released=False):
    return {"id": i, "slot": slot, "finished": finished, "joined": joined, "released": released}


def test_assignment_pick_slot_appends_when_nobody_dropped_out():
    recs = [_rec(1, 0, True), _rec(2, 1, False, NOW - timedelta(minutes=5))]
    assert A.pick_slot(recs, NOW) == (2, [])
    assert A.pick_slot([], NOW) == (0, [])


def test_assignment_pick_slot_refills_dropout_slot_once():
    old = NOW - timedelta(hours=5)
    recs = [_rec(1, 0, True), _rec(2, 1, False, old), _rec(3, 2, False, NOW)]
    assert A.pick_slot(recs, NOW) == (1, [2])
    # once released, the slot is not handed out again
    recs[1]["released"] = True
    assert A.pick_slot(recs, NOW)[0] == 3


def test_assignment_late_finisher_keeps_slot_if_not_yet_released():
    old = NOW - timedelta(hours=5)
    recs = [_rec(1, 0, True), _rec(2, 1, True, old)]
    assert A.pick_slot(recs, NOW) == (2, [])


def test_assignment_simulated_study_is_balanced_over_finishers():
    """30 participants, every 4th drops out: finished orders differ by at most 1."""
    k, seed = 3, "sim"
    recs, finished_orders = [], []
    t = NOW
    for i in range(30):
        t += timedelta(minutes=10)
        slot, released = A.pick_slot(recs, t)
        for r in recs:
            if r["id"] in released:
                r["released"] = True
        drops = i % 4 == 3
        recs.append(_rec(i, slot, finished=not drops, joined=t))
        if not drops:
            finished_orders.append(tuple(A.order_for_slot(k, seed, slot)))
    # a dropout is only detected once the timeout has passed: advance the clock
    # long enough for the remaining ones to be released and re-filled
    for j in range(30, 40):
        t += timedelta(hours=4)
        slot, released = A.pick_slot(recs, t)
        for r in recs:
            if r["id"] in released:
                r["released"] = True
        recs.append(_rec(j, slot, finished=True, joined=t))
        finished_orders.append(tuple(A.order_for_slot(k, seed, slot)))
    # slots of finishers are unique
    assert len({r["slot"] for r in recs if r["finished"] and not r["released"]}) == len(
        [r for r in recs if r["finished"] and not r["released"]]
    )
    counts = Counter(finished_orders)
    assert len(counts) == 6
    assert max(counts.values()) - min(counts.values()) <= 1


def test_assignment_stored_in_participation_and_export_app(app_ctx):
    """Needs the app factory (torch/tensorflow): runs on the Mac."""
    app, db = app_ctx
    from server.platform.persistence.base_models import Participation, User, UserStudy
    from server.plugins.steering.service import participation as part

    user = User(email="a@example.com", password="x", authenticated=True, admin=True)
    study = UserStudy(
        creator=user.email,
        guid="g-assign",
        parent_plugin="sae_steering",
        settings="{}",
        time_created=datetime.utcnow(),
        active=True,
        initialized=True,
    )
    db.session.add_all([user, study])
    db.session.flush()
    rows = []
    for i in range(4):
        p = Participation(
            user_study_id=study.id, time_joined=datetime.utcnow(), uuid="u%d" % i, language="en"
        )
        db.session.add(p)
        db.session.flush()
        rows.append(p)
    with app.test_request_context("/"):
        out = [part.assign_counterbalanced(p, 2) for p in rows]
        # pairs of participants cover both orders
        assert sorted(o[0] for o in out[:2]) == [[0, 1], [1, 0]]
        assert sorted(o[0] for o in out[2:]) == [[0, 1], [1, 0]]
        extra = json.loads(rows[0].extra_data)
        assert extra["assignment_slot"] == 0
        assert extra["approach_order"] == out[0][0]
        assert sorted(extra["approach_labels"]) == ["A", "B"]
        # idempotent
        assert part.assign_counterbalanced(rows[0], 2) == out[0]
