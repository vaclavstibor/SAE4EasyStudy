"""Two entry paths into one study: Prolific and direct (own recruitment).

Prolific (researcher-help.prolific.com, read 2026-11-19, articles 445133, 445178, 445206, 445219):
- the study URL receives ``PROLIFIC_PID``, ``STUDY_ID`` and ``SESSION_ID`` as query parameters;
- completion: ``https://app.prolific.com/submissions/complete?cc=<code>`` (the code is per study);
- returned and timed-out submissions are not reported to the study site; a returned participant cannot
  retake the study through Prolific. Here such a participation stays incomplete, its order slot is released
  after the dropout timeout (assignment.DEFAULT_DROPOUT_TIMEOUT), and the same PID cannot start again.

Direct: the app gives the participant a code (shown on the consent page and on the final page), which is the
handle for a withdrawal request. Both paths get the same consent, elicitation, tasks and questionnaires; only
two consent sentences depend on the channel (study_intro.html).

Privacy: the PID is pseudonymous personal data. It is stored only in the study database
(``Participation.participant_email`` and ``extra_data``); the anonymised export replaces it with a random code,
and the PID <-> code map is written only on request, to a file outside git (export.write_id_map).
"""

from __future__ import annotations

import json
import re
import secrets
from typing import Optional
from urllib.parse import quote

from ..constants import PROLIFIC_BASE_URL

PROLIFIC = "prolific"
DIRECT = "direct"
CHANNELS = (PROLIFIC, DIRECT)

# Prolific IDs are 24 hex characters; accept any short alphanumeric id, reject anything else.
_PROLIFIC_ID = re.compile(r"^[A-Za-z0-9]{1,64}$")
# No 0/O, 1/I/L: the code is read off the screen and typed into an e-mail.
CODE_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
CODE_PATTERN = re.compile(r"^[%s]{3}-[%s]{3}-[%s]{3}$" % ((CODE_ALPHABET,) * 3))


def prolific_ids(args) -> Optional[dict]:
    """``{"pid", "study_id", "session_id"}`` from the query string, or None for a direct entry.

    An invalid PID is treated as a direct entry (it is never stored)."""
    pid = (args.get("PROLIFIC_PID") or "").strip()
    if not pid or not _PROLIFIC_ID.match(pid):
        return None
    out = {"pid": pid}
    for key, name in (("study_id", "STUDY_ID"), ("session_id", "SESSION_ID")):
        value = (args.get(name) or "").strip()
        out[key] = value if _PROLIFIC_ID.match(value or "-") else None
    return out


def new_participant_code() -> str:
    """A code like ``K7Q-4MZ-2HD`` (31^9 ~ 2.6e13 codes)."""
    chars = [secrets.choice(CODE_ALPHABET) for _ in range(9)]
    return "-".join("".join(chars[i:i + 3]) for i in (0, 3, 6))


def completion_url(code: Optional[str]) -> Optional[str]:
    code = (code or "").strip()
    return f"{PROLIFIC_BASE_URL}?cc={quote(code, safe='')}" if code else None


def extra_of(participation) -> dict:
    try:
        extra = json.loads(participation.extra_data) if participation and participation.extra_data else {}
    except ValueError:
        return {}
    return extra if isinstance(extra, dict) else {}


def channel_of(participation) -> str:
    extra = extra_of(participation)
    if extra.get("channel") in CHANNELS:
        return extra["channel"]
    return PROLIFIC if extra.get("PROLIFIC_PID") else DIRECT


def join_decision(existing, session_participation_id) -> str:
    """What a Prolific join does when this PID already has a participation in the study.

    - ``new``: no earlier participation of this PID;
    - ``resume``: it is the participation of this browser session (a reload or a reopened tab);
    - ``already-completed``: the PID finished the study (one participation per PID);
    - ``already-started``: the PID started in another browser session (or returned / timed out on
      Prolific); starting again would give a second, informed participation, so it is refused.
    """
    if existing is None:
        return "new"
    if session_participation_id is not None and existing.id == session_participation_id:
        return "resume"
    if existing.time_finished is not None:
        return "already-completed"
    return "already-started"


# The two consent sentences that depend on the channel (author's choice, 2026-11-19). Everything else in the
# consent is the same for both paths and stays in study_intro.html.
CONSENT_COMPENSATION = {
    PROLIFIC: (
        "I do not require any further monetary compensation for my participation in the research beyond what "
        "has been offered via the Prolific.com service."
    ),
    # Direct participants are unpaid volunteers; the consent says nothing about payment (author, 2026-12-29).
    DIRECT: "",
}
CONSENT_WITHDRAWAL = {
    PROLIFIC: (
        "You can always revert your consent to use your data - just write to us an email with your details "
        "(Prolific identifier, time when you started participation etc.)."
    ),
    DIRECT: (
        "You can always revert your consent to use your data - just write to us an email with your details "
        "(your participant code, shown on this page and on the final page, time when you started "
        "participation etc.)."
    ),
}
