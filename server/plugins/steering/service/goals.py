"""The goal a participant states (``require_goal``).

A short required free text (at most 200 characters). With ``goal_scope`` "study" (default, 2026-12-11) it is asked ONCE,
after the movie picking and before the first block, and is the goal of every block: a ``study-goal`` event (free text:
withheld from an anonymised export until reviewed), kept in the session for the page flow and shown again in each
block's questionnaire (item G1) and in the recall aid. With ``goal_scope`` "block" (the earlier behaviour) it is asked
before iteration 1 of every approach and written as a ``goal-text`` event per block. Keep free of heavy imports.
"""

from __future__ import annotations

from typing import Optional, Tuple

from flask import session

from server.platform.eventlog.models import StudyEvent

GOAL_MAX_CHARS = 200
GOAL_EVENT = "goal-text"  # one per block (goal_scope "block")
STUDY_GOAL_EVENT = "study-goal"  # one per study (goal_scope "study")
SESSION_STUDY_KEY = "study_goal"


def goal_required(conf: dict) -> bool:
    return bool((conf or {}).get("require_goal"))


def scope_of(conf: dict) -> str:
    """"study" (default: one goal for the whole study) or "block" (one goal per approach, the earlier behaviour)."""
    return "block" if str((conf or {}).get("goal_scope") or "").strip().lower() == "block" else "study"


def clean_goal(raw, scope: str = "block") -> Tuple[str, Optional[str]]:
    """``(text, error)``: whitespace is collapsed; empty or too long is an error."""
    text = " ".join(str(raw or "").split())
    if not text:
        return "", ("Please write your goal." if scope == "study" else "Please write your goal for this approach.")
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


def study_goal_from_log(participation_id: int) -> Optional[str]:
    row = (
        StudyEvent.query.filter(
            StudyEvent.participation_id == participation_id,
            StudyEvent.type == STUDY_GOAL_EVENT,
        )
        .order_by(StudyEvent.seq.desc())
        .first()
    )
    text = (row.payload or {}).get("text") if row is not None else None
    return text or None


def get_goal(phase: int) -> Optional[str]:
    """The goal of block ``phase`` (goal_scope "block"): from the session, else from the event log."""
    stored = (session.get("goals_by_phase") or {}).get(str(int(phase)))
    if stored:
        return stored
    participation_id = session.get("participation_id")
    return goal_from_log(participation_id, phase) if participation_id else None


def get_study_goal() -> Optional[str]:
    """The one study goal (goal_scope "study"): from the session, else from the event log."""
    stored = session.get(SESSION_STUDY_KEY)
    if stored:
        return stored
    participation_id = session.get("participation_id")
    return study_goal_from_log(participation_id) if participation_id else None


def goal_for_block(conf: dict, phase: int) -> Optional[str]:
    """The goal shown for block ``phase``: the study goal (goal_scope "study", the same text in every block) or the
    block's own goal (goal_scope "block")."""
    return get_study_goal() if scope_of(conf) == "study" else get_goal(phase)


def remember_goal(phase: int, text: str) -> None:
    goals = dict(session.get("goals_by_phase") or {})
    goals[str(int(phase))] = text
    session["goals_by_phase"] = goals


def remember_study_goal(text: str) -> None:
    session[SESSION_STUDY_KEY] = text
