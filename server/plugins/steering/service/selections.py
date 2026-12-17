"""Monitoring selections on the recommendation lists (2026-12-11).

Three kinds of interaction are kept apart: the initial preference elicitation (builds the starting profile), the
MONITORING selections here (a click on a poster of the list on screen: zero steering weight, never a model update) and the
explicit steering actions of S, T and C. This module holds (a) the ticks of the list on screen, so a reload restores them,
(b) the label of a selection (``starting`` on the starting list, ``monitoring`` on a later one), (c) what the event log
says was selected, per block and per list (the recall aid and the block summary read it) and (d) the pre-fill of a later
block's starting list (2026-12-17). Keep free of heavy imports.

The pre-fill: the starting list is built from the liked movies alone, so it is the same list in every block, and the
participant was asked to select from it again in each block. From the second block on its ticks open filled in with the
selection confirmed on the starting list of the latest earlier block (study option ``prefill_starting_selection``,
default on); the participant changes them or confirms them as they are. A selection has no steering weight, so nothing
about the recommendations changes; the log says what was filled in and what the participant changed.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from flask import session

from ..persistence.models import SaeSteeringEvent
from .steering_state import block_scope

SESSION_KEY = "list_selection"
PREFILL_KEY = "list_selection_prefill"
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


# -- the pre-fill of a later block's starting list ---------------------------------------------------------------

def prefill_state() -> Optional[dict]:
    """The pre-fill of the block on screen, ``{"scope", "source", "ids", "not_on_list"}``, or None when this block's
    starting list was not looked at for a pre-fill yet. ``ids`` is empty when there was nothing to fill in."""
    raw = session.get(PREFILL_KEY)
    if not isinstance(raw, dict) or raw.get("scope") != block_scope():
        return None
    return raw


def prefilled_ids() -> List[int]:
    """The movies filled in on the starting list of the block on screen (empty: none, or another list is on screen)."""
    if list_number() != 1:
        return []
    return [int(m) for m in (prefill_state() or {}).get("ids", [])]


def earlier_starting_selection(participation_id: int, approach_index: int) -> Optional[tuple]:
    """``(block, ids)`` of the latest earlier block that confirmed its starting list, or None."""
    for block in range(int(approach_index) - 1, -1, -1):
        ids = starting_confirmation(participation_id, block)
        if ids is not None:
            return block, ids
    return None


def prefill_starting_list(participation_id: int, approach_index: int, on_list) -> Optional[dict]:
    """Fill the ticks of the starting list on screen in, once per block: the movies of the latest earlier block's
    confirmed starting selection that are on this list, in the list's order. Returns ``{"source", "ids", "not_on_list"}``
    when ticks were filled in now (the caller logs it), else None: the first block, another list, done already for this
    block (a reload keeps what the participant made of it), a selection already started or confirmed, no earlier
    confirmation, or nothing of it on this list."""
    if int(approach_index) < 1 or list_number() != 1 or prefill_state() is not None:
        return None
    if session.get("iteration_preferences_approved") or current_ids():
        return None
    found = earlier_starting_selection(participation_id, approach_index)
    if found is None:
        return None
    source, ids = found
    wanted = set(ids)
    shown = []
    for movie in on_list or []:
        try:
            value = int(movie)
        except (TypeError, ValueError):
            continue
        if value not in shown:
            shown.append(value)
    keep = [m for m in shown if m in wanted]
    missing = sorted(wanted - set(shown))
    session[PREFILL_KEY] = {"scope": block_scope(), "source": int(source), "ids": keep, "not_on_list": missing}
    if not keep:
        return None
    _save(keep)
    return {"source": int(source), "ids": keep, "not_on_list": missing}


def prefill_changes(confirmed) -> Optional[dict]:
    """For the confirmation on a starting list that was filled in: the additive fields of ``preferences-approved``
    (what was filled in, what the participant took out, what they added). None when nothing was filled in."""
    state = prefill_state()
    if state is None or not state.get("ids") or list_number() != 1:
        return None
    filled = [int(m) for m in state["ids"]]
    chosen = {int(m) for m in confirmed or []}
    return {
        "prefilled_movie_ids": filled,
        "prefill_source_approach_index": int(state.get("source", 0)),
        "prefill_removed": sorted(set(filled) - chosen),
        "prefill_added": sorted(chosen - set(filled)),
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
