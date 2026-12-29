"""What acts on the list, per block: to tell a round that changed nothing (THREEWAY.md, ALIGNMENT K4).

The state that acts after a request is the cumulative slider values, the text request in force and the example
marks of the block. If it equals the state that produced the previous list, the round changed nothing: the next
list continues from the same settings and only skips the movies already shown in the block. The answer carries
``NO_CHANGE_MESSAGE``, which the study page does not show (the note left the page with its redesign); since
2026-12-29 the page asks before such a request instead. Scoped by (study guid, block), like the text request.
Keep free of heavy imports.
"""

from __future__ import annotations

from typing import Iterable, Optional

from flask import session

SESSION_KEY = "steering_state_at_last_list"

#: Sent with a list that follows a round without any change. The study page does not show it.
NO_CHANGE_MESSAGE = (
    "Nothing was changed in this round, so this list follows the same settings as the previous one. "
    "It only shows movies you have not seen yet in this approach."
)


def block_scope() -> str:
    guid = str(session.get("user_study_guid") or session.get("user_study_id") or "")
    return "%s:%d" % (guid, int(session.get("current_phase", 0) or 0))


def steering_state(adjustments: Optional[dict] = None, text_query: str = "", example_rounds: Iterable = (),
                   text_clauses: Optional[Iterable] = None) -> dict:
    """The acting state in a comparable form: non-zero slider values (4 decimals), the text in force and the
    marks of every non-empty example round (movie id, direction). Text bridge: ``text_clauses`` (the block's active
    clauses with counts) is kept as ``clauses`` too, so the vector at the previous list can be recomputed from the
    clauses instead of from a re-parsed string; ``text`` is then their readable form."""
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
    state = {"adjustments": values, "text": str(text_query or "").strip(), "examples": rounds}
    if text_clauses:
        state["clauses"] = [{"phrase": str(c.get("phrase") or ""), "query": str(c.get("query") or ""),
                             "sign": int(c["sign"]), "count": int(c.get("count", 1))} for c in text_clauses]
    return state


EMPTY_STATE = steering_state()


def state_at_last_list() -> dict:
    stored = session.get(SESSION_KEY) or {}
    if not isinstance(stored, dict) or stored.get("scope") != block_scope():
        return dict(EMPTY_STATE)
    return stored.get("state") or dict(EMPTY_STATE)


def remember(state: dict) -> None:
    session[SESSION_KEY] = {"scope": block_scope(), "state": state}
