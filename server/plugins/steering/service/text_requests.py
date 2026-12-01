"""Condition T (text bridge): the requests of a block add up (study author, 2026-12-01).

The same algebra as C and S: user vector' = user vector + the sum of the steps of all the block's requests. The state
of a block is an ordered list of ACTIVE CLAUSES, each ``{phrase, query, sign, count}`` as the parser returns the
clause (``text_bridge.parse_clauses``) plus how many times it was asked, and this round's DRAFT: the request the
participant applied since the last list. Applying again in the same round replaces the draft (a rephrase corrects it).
"Get Recommendations" commits the draft with ``merge_clause``:

- the same clause text (``query``, lower case, white space collapsed) and the same sign: count + 1;
- the same text, the opposite sign: count - 1 on the existing entry, removed at 0 ("less X" cancels "more X");
- otherwise appended.

The acting vector is the sum over the active clauses of count * (that clause's signed step), computed by the bridge
clause by clause (``request_step(..., clauses=)``): with one request in the block it is the vector of that request.
Scoped by (study guid, block) like the old single request; cleared at the start of a block, by "Reset all controls"
and by a reset interaction mode. Pure functions first; the session helpers at the end. Keep free of heavy imports.
"""

from __future__ import annotations

import copy
import re
from typing import Iterable, List, Optional

from flask import session

from .steering_state import block_scope

SESSION_KEY = "text_requests"
_WHITESPACE = re.compile(r"\s+")


def clause_key(clause: dict) -> str:
    """The normalised clause text (lower case, white space collapsed): what "the same clause" means."""
    return _WHITESPACE.sub(" ", str(clause.get("query") or clause.get("phrase") or "")).strip().lower()


def _entry(clause: dict, count: int = 1) -> dict:
    return {"phrase": str(clause.get("phrase") or clause.get("query") or ""), "query": str(clause.get("query") or ""),
            "sign": 1 if int(clause.get("sign") or 0) >= 0 else -1, "count": int(count)}


def merge_clause(active: List[dict], clause: dict) -> List[dict]:
    """``active`` with one clause (one step) merged in by the rule in the module docstring; a new list."""
    out = [dict(e) for e in active]
    sign = 1 if int(clause.get("sign") or 0) >= 0 else -1
    for i, e in enumerate(out):
        if clause_key(e) != clause_key(clause):
            continue
        if int(e["sign"]) == sign:
            e["count"] = int(e["count"]) + 1
        else:
            e["count"] = int(e["count"]) - 1
            if e["count"] <= 0:
                del out[i]
        return out
    out.append(_entry(clause))
    return out


def commit(active: List[dict], draft_clauses: Iterable[dict]) -> List[dict]:
    """The active clauses after "Get Recommendations": every clause of the draft merged in, in order."""
    out = [dict(e) for e in active]
    for clause in draft_clauses or ():
        out = merge_clause(out, clause)
    return out


def acting(active: List[dict], draft_clauses: Iterable[dict]) -> List[dict]:
    """What will act with the next list (the active clauses merged with the draft), each entry with ``new``: True
    when the draft changed it (or added it), for the page's chips. A clause the draft cancelled is not listed."""
    merged = commit(active, draft_clauses)
    before = {clause_key(e): (int(e["sign"]), int(e["count"])) for e in active}
    return [dict(e, new=before.get(clause_key(e)) != (int(e["sign"]), int(e["count"]))) for e in merged]


def remove_clause(active: List[dict], draft_clauses: Iterable[dict], key: str):
    """Both lists without the clause whose normalised text is ``key`` (every count of it): the chip's remove button."""
    keep = lambda rows: [dict(e) for e in rows if clause_key(e) != key]  # noqa: E731
    return keep(active), keep(draft_clauses or [])


def canonical(entries: Iterable[dict]) -> str:
    """One comparable, readable text of a clause list: ``more: slow science fiction x2; less: action``."""
    parts = []
    for e in entries or ():
        count = int(e.get("count", 1))
        parts.append("%s: %s%s" % ("more" if int(e["sign"]) > 0 else "less", e.get("query") or e.get("phrase"),
                                   " x%d" % count if count > 1 else ""))
    return "; ".join(parts)


def logged(entries: Iterable[dict]) -> List[dict]:
    """The clause list as logged: phrase, query, sign, count."""
    return [{"phrase": str(e.get("phrase") or ""), "query": str(e.get("query") or ""), "sign": int(e["sign"]),
             "count": int(e.get("count", 1))} for e in entries or ()]


# -- the session ------------------------------------------------------------------------------

def _stored() -> dict:
    raw = session.get(SESSION_KEY) or {}
    if not isinstance(raw, dict) or raw.get("scope") != block_scope():
        return {"scope": block_scope(), "active": [], "draft": {"text": "", "clauses": []}, "shown": []}
    return {"scope": raw["scope"], "active": list(raw.get("active") or []),
            "draft": dict(raw.get("draft") or {"text": "", "clauses": []}), "shown": list(raw.get("shown") or [])}


def active_clauses() -> List[dict]:
    return copy.deepcopy(_stored()["active"])


def draft_state() -> dict:
    d = _stored()["draft"]
    return {"text": str(d.get("text") or ""), "clauses": [dict(c) for c in d.get("clauses") or []]}


def shown() -> list:
    """The bars of the acting state as last computed (what a reloaded page draws again)."""
    return copy.deepcopy(_stored()["shown"])


def save(active_clauses: Optional[List[dict]] = None, draft_state: Optional[dict] = None,
         shown_bars: Optional[list] = None) -> None:
    stored = _stored()
    session[SESSION_KEY] = {
        "scope": stored["scope"],
        "active": stored["active"] if active_clauses is None else [dict(e) for e in active_clauses],
        "draft": stored["draft"] if draft_state is None else draft_state,
        "shown": stored["shown"] if shown_bars is None else shown_bars,
    }


def clear() -> None:
    session.pop(SESSION_KEY, None)


def commit_draft() -> List[dict]:
    """"Get Recommendations": the draft joins the active clauses and is emptied; returns the active clauses."""
    stored = _stored()
    merged = commit(stored["active"], stored["draft"].get("clauses") or [])
    save(merged, {"text": "", "clauses": []})
    return merged


def page_state() -> dict:
    """What the page needs after any change and on a reload: the active clauses, the acting ones (with the draft),
    the draft's text and the bars."""
    stored = _stored()
    return {"active": [dict(e, key=clause_key(e)) for e in logged(stored["active"])],
            "acting": [dict(logged([e])[0], new=e["new"], key=clause_key(e))
                       for e in acting(stored["active"], stored["draft"].get("clauses") or [])],
            "draft_text": str(stored["draft"].get("text") or ""), "shown": stored["shown"]}
