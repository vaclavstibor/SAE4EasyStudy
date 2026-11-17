"""The goal a participant states before each block (``require_goal``).

A short required free text (at most 200 characters) is asked before iteration 1 of every
approach. It is written to the event log as a ``goal-text`` event (free text: withheld
from an anonymised export until reviewed), kept in the session for the page flow and shown
again in that block's after-block questionnaire (item G1). Keep free of heavy imports.
"""

from __future__ import annotations

from typing import Optional, Tuple

from flask import session

from server.platform.eventlog.models import StudyEvent

GOAL_MAX_CHARS = 200
GOAL_EVENT = "goal-text"


def goal_required(conf: dict) -> bool:
    return bool((conf or {}).get("require_goal"))


def clean_goal(raw) -> Tuple[str, Optional[str]]:
    """``(text, error)``: whitespace is collapsed; empty or too long is an error."""
    text = " ".join(str(raw or "").split())
    if not text:
        return "", "Please write your goal for this approach."
    if len(text) > GOAL_MAX_CHARS:
        return text, "Please keep your goal within %d characters." % GOAL_MAX_CHARS
    return text, None


def goal_from_log(participation_id: int, phase: int) -> Optional[str]:
    row = (
        StudyEvent.query.filter(
            StudyEvent.participation_id == participation_id,
            StudyEvent.type == GOAL_EVENT,
            StudyEvent.approach_index == int(phase),
        )
        .order_by(StudyEvent.seq.desc())
        .first()
    )
    text = (row.payload or {}).get("text") if row is not None else None
    return text or None


def get_goal(phase: int) -> Optional[str]:
    """The goal of block ``phase``: from the session, else from the event log."""
    stored = (session.get("goals_by_phase") or {}).get(str(int(phase)))
    if stored:
        return stored
    participation_id = session.get("participation_id")
    return goal_from_log(participation_id, phase) if participation_id else None


def remember_goal(phase: int, text: str) -> None:
    goals = dict(session.get("goals_by_phase") or {})
    goals[str(int(phase))] = text
    session["goals_by_phase"] = goals
