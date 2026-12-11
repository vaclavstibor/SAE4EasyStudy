"""Monitoring selections on the recommendation lists (2026-12-11).

Three kinds of interaction are kept apart: the initial preference elicitation (builds the starting profile), the
MONITORING selections here (a click on a poster of the list on screen: zero steering weight, never a model update) and the
explicit steering actions of S, T and C. This module holds (a) the ticks of the list on screen, so a reload restores them,
(b) the label of a selection (``starting`` on the starting list, ``monitoring`` on a later one) and (c) what the event log
says was selected, per block and per list (the recall aid and the block summary read it). Keep free of heavy imports.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from flask import session

from ..persistence.models import SaeSteeringEvent
from .steering_state import block_scope

SESSION_KEY = "list_selection"
STARTING = "starting"
MONITORING = "monitoring"


def scope_label(list_number: int) -> str:
    """``starting`` for a selection on the starting list (list 1), ``monitoring`` on every later list."""
    return STARTING if int(list_number) <= 1 else MONITORING


def list_number() -> int:
    """The list on screen: the session's iteration (1 = starting list ... num_iterations + 1 = final list)."""
    return int(session.get("iteration", 1) or 1)


def _stored() -> Optional[dict]:
    raw = session.get(SESSION_KEY)
    if not isinstance(raw, dict):
        return None
    if raw.get("scope") != block_scope() or int(raw.get("list", -1)) != list_number():
        return None  # another block or another list: nothing is ticked yet
    return raw


def current_ids() -> List[int]:
    """The movies ticked on the list on screen (empty after a new list)."""
    stored = _stored()
    return [int(m) for m in (stored or {}).get("ids", [])]


def _save(ids: List[int]) -> None:
    session[SESSION_KEY] = {"scope": block_scope(), "list": list_number(), "ids": [int(m) for m in ids]}


def mark(movie_id: int, action: str) -> List[int]:
    """A click: ``like`` ticks the movie, anything else (``neutral``) unticks it. Returns the ticked ids."""
    ids = current_ids()
    movie_id = int(movie_id)
    if action == "like":
        if movie_id not in ids:
            ids.append(movie_id)
    else:
        ids = [m for m in ids if m != movie_id]
    _save(ids)
    return ids


def set_ids(ids) -> List[int]:
    """The confirmed selection (the page sends every movie ticked on the list): replaces the ticks."""
    clean = []
    for movie in ids or []:
        try:
            value = int(movie)
        except (TypeError, ValueError):
            continue
        if value not in clean:
            clean.append(value)
    _save(clean)
    return clean


def page_state() -> dict:
    """What the steering page needs to restore the ticks of the list on screen after a reload."""
    return {
        "ids": current_ids(),
        "list_number": list_number(),
        "confirmed": bool(session.get("iteration_preferences_approved", False)),
    }


# -- from the event log -----------------------------------------------------------------------------------------

def _events(participation_id: int, approach_index: int, event_type: str):
    return (
        SaeSteeringEvent.query.filter_by(
            participation_id=participation_id, approach_index=int(approach_index), event_type=event_type
        )
        .order_by(SaeSteeringEvent.id)
        .all()
    )


def _list_of(event) -> int:
    payload = event.raw_payload or {}
    try:
        return int(payload.get("list_number") or event.iteration or 1)
    except (TypeError, ValueError):
        return 1


def selected_by_list(participation_id: int, approach_index: int) -> Dict[int, List[dict]]:
    """``{list_number: [{movie_id, recommendation_set_id, rank}]}``: the movies the participant ticked in the block, per
    list, from the block's ``movie-feedback`` events (the latest state of each movie on a list: a later ``neutral`` takes
    the tick back), in the order of the first click."""
    state: Dict[int, Dict[int, dict]] = {}
    for event in _events(participation_id, approach_index, "movie-feedback"):
        payload = event.raw_payload or {}
        try:
            movie_id = int(payload.get("movie_id"))
        except (TypeError, ValueError):
            continue
        per_list = state.setdefault(_list_of(event), {})
        entry = per_list.setdefault(movie_id, {"movie_id": movie_id, "order": len(per_list)})
        entry.update(
            liked=payload.get("action") == "like",
            recommendation_set_id=payload.get("recommendation_set_id"),
            rank=payload.get("rank"),
        )
    out: Dict[int, List[dict]] = {}
    for number, movies in sorted(state.items()):
        rows = [m for m in sorted(movies.values(), key=lambda m: m["order"]) if m["liked"]]
        if rows:
            out[number] = [{"movie_id": m["movie_id"], "recommendation_set_id": m["recommendation_set_id"],
                            "rank": m["rank"]} for m in rows]
    return out


def starting_confirmation(participation_id: int, approach_index: int) -> Optional[List[int]]:
    """The movies of the block's last confirmation on the starting list (preferences-approved at list 1), or None when
    the starting list was never confirmed (selection_scope legacy, or a block that stopped there)."""
    last = None
    for event in _events(participation_id, approach_index, "preferences-approved"):
        if _list_of(event) == 1:
            last = event
    if last is None:
        return None
    ids = []
    for movie in (last.raw_payload or {}).get("liked_movies") or []:
        try:
            ids.append(int(movie))
        except (TypeError, ValueError):
            continue
    return sorted(set(ids))
