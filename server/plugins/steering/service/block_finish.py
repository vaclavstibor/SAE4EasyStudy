"""A block can end before its last round (study author, 2026-12-01): "Finish with this list".

From round 2 on, once the selection on the list on screen is confirmed, the participant may declare the list good
enough. That list becomes the block's final list: its confirmed selection is the final selection, no new list is
fetched and the flow goes on as after the normal final list (the questionnaire). The server records per block
``finished_early`` and ``rounds_used`` (the list requests sent: the number of lists shown minus the starting one) in the
block's summary and in a ``block-finished-early`` event. Scoped by (study guid, block) like the other block state.
Keep free of heavy imports.
"""

from __future__ import annotations

from typing import Optional

from flask import session

from .steering_state import block_scope

SESSION_KEY = "block_finish"

#: What a refused request says (never shown by the page: it offers the button only when the request is allowed).
NOT_YET = "Finishing early is offered from round 2 on, once you have seen a list that you steered."
ALREADY_FINAL = "This is already the final list of this part."
UNCONFIRMED = "Please confirm your movie selections first."
NOT_ALLOWED = "Finishing a part early is not offered in this study."


def refusal(iteration: int, max_iterations: int, locked_final: bool, approved: bool, finished: bool) -> Optional[str]:
    """Why a finish request is refused (None = allowed): round 1 has no steered list yet, the final list (or a block that
    already finished) cannot be finished again, and the selection on the list on screen must be confirmed."""
    if finished or locked_final or int(iteration) > int(max_iterations):
        return ALREADY_FINAL
    if int(iteration) < 2:
        return NOT_YET
    if not approved:
        return UNCONFIRMED
    return None


def _stored() -> dict:
    raw = session.get(SESSION_KEY) or {}
    return raw if isinstance(raw, dict) and raw.get("scope") == block_scope() else {}


def finished_early() -> bool:
    return bool(_stored().get("finished_early"))


def mark(round_number: int, pending_changes: bool) -> None:
    session[SESSION_KEY] = {"scope": block_scope(), "finished_early": True, "round": int(round_number),
                            "rounds_used": int(round_number) - 1, "pending_changes": bool(pending_changes)}


def summary_fields(iteration: int) -> dict:
    """The block's ``finished_early`` and ``rounds_used`` for its summary: the list requests sent in the block (every list
    shown after the starting one came from one request, so ``iteration - 1``)."""
    return {"finished_early": finished_early(), "rounds_used": max(0, int(iteration) - 1)}
