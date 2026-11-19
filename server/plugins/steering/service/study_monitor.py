"""Admin view of a running study: who is counted, slot fill by order and channel, incomplete participations.

Flags (``Participation.extra_data``): ``test`` (an admin preview or a participation the admin marked as a test)
and ``withdrawn`` (consent withdrawn). A flagged participation is left out of every export
(server/platform/eventlog/export.py) and of every count shown to the admin; flagging it releases its
counterbalancing slot so a real participant fills it.
"""

from __future__ import annotations

import datetime
import json
from typing import Dict, List, Optional

from server.platform.eventlog.models import StudyEvent
from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db

from ..persistence.models import SaeOrderSlot
from ..study_config import normalize_study_config
from .assignment import DEFAULT_DROPOUT_TIMEOUT
from .channel import channel_of, extra_of

FLAGS = ("test", "withdrawn")


def flag_of(participation) -> Optional[str]:
    extra = extra_of(participation)
    if extra.get("withdrawn"):
        return "withdrawn"
    if extra.get("test"):
        return "test"
    return None


def excluded_ids(study_id: int) -> List[int]:
    """Ids of the study's flagged participations (never counted, never exported)."""
    rows = db.session.query(Participation).filter(Participation.user_study_id == study_id).all()
    return [p.id for p in rows if flag_of(p) is not None]


def set_flag(participation: Participation, flag: str, value: bool) -> dict:
    """Set or clear ``flag`` on the participation; setting it releases the order slot. Returns the extra data."""
    if flag not in FLAGS:
        raise ValueError("unknown flag %r" % flag)
    extra = extra_of(participation)
    if value:
        extra[flag] = True
        released = SaeOrderSlot.query.filter(SaeOrderSlot.participation_id == participation.id).delete()
        if released:
            extra["slot_released"] = True
    else:
        extra.pop(flag, None)
    participation.extra_data = json.dumps(extra)
    db.session.commit()
    return extra


def _order_name(order, models) -> str:
    try:
        return " → ".join(str(models[int(i)].get("id") or i) for i in order)
    except (TypeError, ValueError, IndexError):
        return "?"


def _stage(participation_id: int) -> Optional[str]:
    """The type of the participation's last server event (where it stopped)."""
    row = (
        StudyEvent.query.filter(StudyEvent.participation_id == participation_id, StudyEvent.source == "server")
        .order_by(StudyEvent.seq.desc())
        .first()
    )
    return row.type if row is not None else None


def study_monitor(guid: str, now: Optional[datetime.datetime] = None) -> dict:
    """Counts without flagged participations, slot fill by order x channel, the incomplete list."""
    now = now or datetime.datetime.utcnow()
    study = UserStudy.query.filter(UserStudy.guid == guid).first()
    if study is None:
        raise LookupError(guid)
    conf = normalize_study_config(json.loads(study.settings or "{}"))
    models = list(conf.get("models") or [])
    parts = Participation.query.filter(Participation.user_study_id == study.id).order_by(Participation.id).all()

    totals: Dict[str, int] = {"started": 0, "completed": 0, "in_progress": 0, "abandoned": 0, "test": 0, "withdrawn": 0}
    slots: Dict[tuple, Dict[str, int]] = {}
    incomplete: List[dict] = []
    flagged: List[dict] = []
    for p in parts:
        extra = extra_of(p)
        flag = flag_of(p)
        if flag:
            totals[flag] += 1
            flagged.append({"participation_id": p.id, "flag": flag, "channel": channel_of(p),
                            "preview": bool(extra.get("preview"))})
            continue
        totals["started"] += 1
        if p.time_finished is not None:
            status = "completed"
        elif p.time_joined is not None and now - p.time_joined > DEFAULT_DROPOUT_TIMEOUT:
            status = "abandoned"
        else:
            status = "in_progress"
        totals[status] += 1
        order = extra.get("approach_order")
        key = (_order_name(order, models) if order is not None else "not assigned yet", channel_of(p))
        cell = slots.setdefault(key, {"completed": 0, "in_progress": 0, "abandoned": 0})
        cell[status] += 1
        if status != "completed":
            incomplete.append({
                "participation_id": p.id,
                "channel": channel_of(p),
                "joined": p.time_joined.isoformat(timespec="seconds") if p.time_joined else None,
                "minutes": round((now - p.time_joined).total_seconds() / 60.0, 1) if p.time_joined else None,
                "status": status,
                "order": key[0],
                "slot": extra.get("assignment_slot"),
                "slot_released": bool(extra.get("slot_released")),
                "last_event": _stage(p.id),
            })
    slot_rows = [
        {"order": order, "channel": channel, **cell, "total": sum(cell.values())}
        for (order, channel), cell in sorted(slots.items())
    ]
    preview = [
        {"approach": i, "id": m.get("id"), "name": m.get("name"), "steering_mode": m.get("steering_mode"),
         "url": "/sae_steering/join?guid=%s&preview=%d" % (study.guid, i)}
        for i, m in enumerate(models)
    ]
    return {"guid": study.guid, "totals": totals, "slots": slot_rows, "incomplete": incomplete,
            "flagged": flagged, "preview": preview}
