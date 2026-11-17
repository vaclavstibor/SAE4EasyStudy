"""Counterbalanced assignment of approach orders and neutral labels.

Pure Python (no Flask, no database) so it can be unit-tested anywhere.

Order: permuted-block assignment over all k! orders of the study's k approaches.
Participants take *slots* 0, 1, 2, ...; slot ``s`` belongs to block ``s // k!``
and gets the order at position ``s % k!`` of that block's seeded shuffle of all
orders. Every complete block therefore uses each order exactly once. A slot
whose participant dropped out (never finished within ``timeout``) is released
and handed to the next participant, so the finished sample stays balanced.

Labels: a random mapping of the neutral labels (A, B, ...) to approaches, drawn
per participant, independent of the order and fixed for that participant.
"""

import itertools
import random
import string
from datetime import timedelta

DEFAULT_DROPOUT_TIMEOUT = timedelta(hours=3)


def all_orders(k):
    """All k! orders of approach indices 0..k-1, in lexicographic order."""
    return [list(p) for p in itertools.permutations(range(k))]


def order_for_slot(k, seed, slot):
    """The order of slot ``slot`` under permuted blocks of size k! seeded by ``seed``."""
    orders = all_orders(k)
    block, pos = divmod(int(slot), len(orders))
    random.Random("%s|block|%d" % (seed, block)).shuffle(orders)
    return orders[pos]


def label_mapping(k, seed, participant_key):
    """``labels[approach_index]`` -> neutral label, a random bijection per participant.

    Independent of the order: drawn from its own seeded stream.
    """
    names = [string.ascii_uppercase[i] if i < 26 else "L%d" % i for i in range(k)]
    random.Random("%s|labels|%s" % (seed, participant_key)).shuffle(names)
    return names


def pick_slot(records, now, timeout=DEFAULT_DROPOUT_TIMEOUT):
    """Choose the slot for a new participant and the records whose slot is released.

    ``records``: dicts with ``id``, ``slot`` (int), ``finished`` (bool), ``joined``
    (datetime or None) and ``released`` (bool, slot already handed on).
    A record occupies its slot unless released; an unfinished one whose join time
    is older than ``timeout`` has dropped out: its slot is reused (lowest first)
    and it is returned in ``released_ids``.
    Returns ``(slot, released_ids)``.
    """
    occupied = set()
    droppable = {}  # slot -> record id, only slots held by dropouts
    for r in records:
        if r.get("slot") is None or r.get("released"):
            continue
        slot = int(r["slot"])
        dropped = (
            not r.get("finished")
            and r.get("joined") is not None
            and now - r["joined"] > timeout
        )
        if dropped:
            droppable.setdefault(slot, []).append(r["id"])
        else:
            occupied.add(slot)
    free = sorted(s for s in droppable if s not in occupied)
    if free:
        slot = free[0]
        return slot, list(droppable[slot])
    top = max(occupied | set(droppable), default=-1)
    return top + 1, []


def neutral_label(raw_order, labels, phase_idx, prefix="Approach "):
    """The neutral name the participant sees for the ``phase_idx``-th block.

    ``raw_order[phase]`` is the index of the configured approach run in that block and
    ``labels[approach_index]`` its neutral label (see ``label_mapping``). Returns None
    when there is no valid mapping (the caller falls back to the configured name).
    """
    try:
        raw = int(raw_order[int(phase_idx)])
        return "%s%s" % (prefix, labels[raw])
    except (TypeError, ValueError, IndexError, KeyError):
        return None


FORCED_CHOICE_FIELDS = ("f1_preference", "f2_better_recs", "f3_more_control", "f4_easier")


def label_to_condition(model_ids, labels):
    """``{"A": "s", "B": "t"}``: the neutral label of each configured approach id."""
    return {str(labels[i]): str(model_ids[i]) for i in range(min(len(model_ids), len(labels)))}


def forced_choice_conditions(answers, model_ids, labels, fields=FORCED_CHOICE_FIELDS):
    """Map the A/B answers of the forced choices back to the study's conditions.

    ``model_ids`` are the configured approach ids in config order and ``labels[i]`` the
    neutral label of approach i (the participant's mapping). An answer that is not one of
    the labels maps to None. Returns ``{field: condition id or None}``.
    """
    mapping = label_to_condition(model_ids, labels)
    return {f: mapping.get(str((answers or {}).get(f, "")).strip().upper()) for f in fields}
