"""One line about a list's unit-effect record (``debug.unit_effect``, recommendation/unit_effect.py): the units that
gained and lost most in the SAE's reading of the participant, and the size of the step. Display only; a list without a
record, or whose record failed, reads ``not recorded``. Shared by the participant page and the step list."""

from __future__ import annotations

from typing import Optional

NOT_RECORDED = "SAE units: not recorded"


def _units(rows, limit: int) -> str:
    parts = []
    for r in (rows or [])[:limit]:
        if not isinstance(r, dict):
            continue
        name = r.get("label") or r.get("concept") or "no concept"
        parts.append("%s %s %+.3f" % (r.get("unit"), name, float(r.get("diff") or 0.0)))
    return ", ".join(parts) or "none"


def unit_effect_of(payload) -> Optional[dict]:
    debug = payload.get("debug") if isinstance(payload, dict) else None
    effect = debug.get("unit_effect") if isinstance(debug, dict) else None
    return effect if isinstance(effect, dict) and "error" not in effect and "gained" in effect else None


def unit_line(payload, limit: int = 3) -> str:
    """``SAE units, whole step of the block so far, up: 12 Label +0.310, ...; down: ...; step |delta_h|/|h| 0.120`` (``step zero`` when nothing steered)."""
    effect = unit_effect_of(payload)
    if effect is None:
        return NOT_RECORDED
    norms = effect.get("norms") if isinstance(effect.get("norms"), dict) else {}
    ratio = norms.get("ratio")
    step = "step zero" if effect.get("step_zero") else "step |delta_h|/|h| %s" % (
        "%.3f" % float(ratio) if isinstance(ratio, (int, float)) else "?")
    if effect.get("step_zero"):
        return "SAE units: %s" % step
    return "SAE units, whole step of the block so far, up: %s; down: %s; %s" % (_units(effect.get("gained"), limit), _units(effect.get("lost"), limit), step)
