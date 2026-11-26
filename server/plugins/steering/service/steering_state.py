"""What acts on the list, per block: to tell a round that changed nothing (THREEWAY.md, ALIGNMENT K4).

The state that acts after a request is the cumulative slider values, the text request in force and the example
marks of the block. If it equals the state that produced the previous list, the round changed nothing: the next
list continues from the same settings and only skips the movies already shown in the block, and the page says so
(``NO_CHANGE_MESSAGE``, the same words in every condition). Scoped by (study guid, block), like the text request.
Keep free of heavy imports.
"""

from __future__ import annotations

from typing import Iterable, Optional

from flask import session

SESSION_KEY = "steering_state_at_last_list"

#: Shown above a list that follows a round without any change (participant-visible wording).
NO_CHANGE_MESSAGE = (
    "Nothing was changed in this round, so this list follows the same settings as the previous one. "
    "It only shows movies you have not seen yet in this approach."
)


def block_scope() -> str:
    guid = str(session.get("user_study_guid") or session.get("user_study_id") or "")
    return "%s:%d" % (guid, int(session.get("current_phase", 0) or 0))


def steering_state(adjustments: Optional[dict] = None, text_query: str = "", example_rounds: Iterable = ()) -> dict:
    """The acting state in a comparable form: non-zero slider values (4 decimals), the text in force and the
    marks of every non-empty example round (movie id, direction)."""
    values = {}
    for key, value in (adjustments or {}).items():
        v = round(float(value), 4)
        if abs(v) > 0.001:
            values[str(key)] = v
    rounds = []
    for marks in example_rounds or ():
        pairs = sorted((int(m["movie_id"]), int(m["direction"])) for m in marks or () if int(m.get("direction", 0)))
        if pairs:
            rounds.append([list(p) for p in pairs])
    return {"adjustments": values, "text": str(text_query or "").strip(), "examples": rounds}


EMPTY_STATE = steering_state()


def state_at_last_list() -> dict:
    stored = session.get(SESSION_KEY) or {}
    if not isinstance(stored, dict) or stored.get("scope") != block_scope():
        return dict(EMPTY_STATE)
    return stored.get("state") or dict(EMPTY_STATE)


def remember(state: dict) -> None:
    session[SESSION_KEY] = {"scope": block_scope(), "state": state}
