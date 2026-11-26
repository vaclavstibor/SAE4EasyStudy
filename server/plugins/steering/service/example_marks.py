"""Condition C ("clicks"): the marks of a block, per request, in the session; the step is computed from them.

The step is a function of the marks (recommendation/example_step.py), so only the marks are kept, as the text
condition keeps only its request. Scoped by (study guid, block): a block's marks never act in another block.
``rounds()`` lists each committed request's marks in order; a request is committed by "Get Recommendations"
(``commit``, keyed by the iteration, so a retried request replaces its own round). Cleared by "Reset all
controls", at the start of a block and when the steering page is built (as the slider values are).
Keep free of heavy imports.
"""

from __future__ import annotations

from typing import List

from flask import session

from .steering_state import block_scope

SESSION_KEY = "example_marks"


def _stored() -> dict:
    raw = session.get(SESSION_KEY) or {}
    if not isinstance(raw, dict) or raw.get("scope") != block_scope():
        return {"scope": block_scope(), "rounds": []}
    return {"scope": raw["scope"], "rounds": list(raw.get("rounds") or [])}


def rounds() -> List[list]:
    """The marks of each committed request of the block, oldest first."""
    return [list(r.get("marks") or []) for r in _stored()["rounds"]]


def commit(iteration: int, marks: list) -> List[list]:
    """Store the marks of the request made in ``iteration`` (replacing an earlier try of the same iteration);
    returns all rounds of the block."""
    stored = _stored()
    kept = [r for r in stored["rounds"] if int(r.get("iteration", -1)) != int(iteration)]
    kept.append({"iteration": int(iteration), "marks": list(marks)})
    kept.sort(key=lambda r: int(r["iteration"]))
    session[SESSION_KEY] = {"scope": stored["scope"], "rounds": kept}
    return [list(r["marks"]) for r in kept]


def clear() -> None:
    session.pop(SESSION_KEY, None)
