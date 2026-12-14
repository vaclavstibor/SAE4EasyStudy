"""Admin view of a running study: who is counted, slot fill by order and channel, incomplete participations.

Flags (``Participation.extra_data``): ``test`` (an admin preview or a participation the admin marked as a test)
and ``withdrawn`` (consent withdrawn). A flagged participation is left out of every export
(server/platform/eventlog/export.py) and of every count shown to the admin; flagging it releases its
counterbalancing slot so a real participant fills it.

The study dashboard (rebuild of 2026-11-28) also reads ``live`` from here: one row per participant who has started,
has not finished and is not counted as left (``in_progress``), with the participant's code (``code_of``: the code
an anonymised export uses, never a Prolific ID or an e-mail), the order of the approaches, where they are
(``where_now``: read from their server events) and the time since their last recorded event.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
from typing import Dict, List, Optional

from server.platform.eventlog.models import StudyEvent
from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db

from ..persistence.models import SaeOrderSlot
from ..study_config import normalize_study_config
from ..study_presets import CONTROL_WORDS
from .assignment import DEFAULT_DROPOUT_TIMEOUT
from .channel import channel_of, extra_of

FLAGS = ("test", "withdrawn")


# ---- the participant's code and the approaches' short names --------------------------------------------------------


def code_key() -> str:
    """The key of the participants' codes on the researcher pages: ``EXPORT_CODE_KEY`` when it is set (then a code is
    the code every anonymised export gives the participant: an HMAC of the participation's uuid), else a key derived
    from the app's secret key (the export then draws random codes per export, so no fixed code exists to match)."""
    key = os.environ.get("EXPORT_CODE_KEY")
    if key:
        return key
    from flask import current_app

    secret = current_app.secret_key or ""
    secret = secret if isinstance(secret, bytes) else str(secret).encode("utf-8")
    return hmac.new(secret, b"participant codes of the results page", hashlib.sha256).hexdigest()


def code_of(participation, key: Optional[str] = None) -> str:
    """``P-`` and ten hex digits: the anonymised export's code of the participation under ``key`` (``code_key``)."""
    from server.platform.eventlog.export import _Coder

    return _Coder(True, key or code_key()).code(participation)


def condition_names(models: List[dict]) -> List[str]:
    """One short name per approach, in config order: Sliders, Text, Examples (the administration's words for the
    control); the approach's own name when two approaches share a control."""
    words = [CONTROL_WORDS.get(str(m.get("steering_mode") or "sliders"), "?") for m in models]
    out = []
    for model, word in zip(models, words):
        if words.count(word) == 1:
            out.append(word[:1].upper() + word[1:])
        else:
            out.append(str(model.get("name") or model.get("id") or word))
    return out


def _has_block_questionnaire(conf: dict, model: dict) -> bool:
    return bool(model.get("phase_questionnaire_file") or conf.get("phase_questionnaire_file"))


def where_now(events: List[dict], conf: dict, order: Optional[List[int]]) -> dict:
    """Where an unfinished participant is, from their server events in sequence order (dicts with ``type`` and
    ``approach_index``): the consent page, picking movies, or part n of N (the approach, then its goal page, round k,
    the final list or its questionnaire), or the final questions. ``lists_on`` / ``lists_total``: the lists of the part
    shown so far / in all (rounds + the final list)."""
    models = list(conf.get("models") or [])
    names = condition_names(models)
    rounds = int(conf.get("num_iterations") or 3)
    order = [int(i) for i in (order or []) if str(i).lstrip("-").isdigit()]
    n_parts = len(order) or len(models) or 1
    types = [e["type"] for e in events]

    def part(idx: int, stage: str, lists: Optional[int] = None) -> dict:
        model_idx = order[idx] if idx < len(order) else idx
        name = names[model_idx] if 0 <= model_idx < len(names) else "?"
        # the study's one goal (goal_scope study, the default) is asked before the first block only
        asks_goal = conf.get("require_goal") and (conf.get("goal_scope", "study") == "block" or idx == 0)
        word = {"goal": "goal" if asks_goal else "first list", "round": "round %s" % lists,
                "final-list": "final list", "questionnaire": "questionnaire"}[stage]
        return {"stage": stage, "part": idx + 1, "parts": n_parts, "condition": name,
                "round": lists if stage == "round" else None,
                "lists_on": lists if stage in ("round", "final-list") else None, "lists_total": rounds + 1,
                "text": "Part %d of %d · %s · %s" % (idx + 1, n_parts, name, word)}

    def plain(stage: str, text: str) -> dict:
        return {"stage": stage, "part": None, "parts": n_parts, "condition": None, "round": None,
                "lists_on": None, "lists_total": rounds + 1, "text": text}

    started = [e["approach_index"] for e in events if e["type"] == "approach-started" and e["approach_index"] is not None]
    if not started:
        if "elicitation-completed" in types:
            return part(0, "goal")
        if any(t in types for t in ("consent-given", "elicitation-pick", "elicitation-search")):
            return plain("picking", "Picking movies")
        return plain("consent", "Consent page")
    idx = started[-1]
    block = [e["type"] for e in events if e["approach_index"] == idx]
    model_idx = order[idx] if idx < len(order) else idx
    model = models[model_idx] if 0 <= model_idx < len(models) else {}
    done = "approach-questionnaire" in block or (
        "approach-complete" in block and not _has_block_questionnaire(conf, model))
    if done:
        if idx + 1 >= n_parts:
            return plain("final", "Final questions")
        return part(idx + 1, "goal")
    if "approach-complete" in block:
        return part(idx, "questionnaire")
    lists = block.count("recommendations-shown")
    if "block-finished-early" in block:  # ended with the list on screen: the way on is the questionnaire
        return part(idx, "final-list", lists)
    if lists == 0:
        return part(idx, "goal")
    if lists <= rounds:
        return part(idx, "round", lists)
    return part(idx, "final-list", rounds + 1)


def live_rows(study, conf: dict, participations: List[Participation], now: datetime.datetime) -> List[dict]:
    """"In the study right now": the given participations (in progress), each with its code, entry channel, order of
    the approaches, where it is, minutes since joining and seconds since its last recorded event (any source)."""
    if not participations:
        return []
    models = list(conf.get("models") or [])
    names = condition_names(models)
    ids = [p.id for p in participations]
    events: Dict[int, List[dict]] = {i: [] for i in ids}
    last: Dict[int, datetime.datetime] = {}
    rows = (
        db.session.query(StudyEvent.participation_id, StudyEvent.type, StudyEvent.approach_index, StudyEvent.source,
                         StudyEvent.server_ts)
        .filter(StudyEvent.participation_id.in_(ids))
        .order_by(StudyEvent.participation_id, StudyEvent.seq)
        .all()
    )
    for pid, typ, approach_index, source, server_ts in rows:
        if server_ts is not None and (pid not in last or server_ts > last[pid]):
            last[pid] = server_ts
        if source == "server":
            events[pid].append({"type": typ, "approach_index": approach_index})
    key = code_key()
    out = []
    for p in participations:
        extra = extra_of(p)
        order = extra.get("approach_order") if isinstance(extra.get("approach_order"), list) else []
        out.append({
            "participation_id": p.id,
            "code": code_of(p, key),
            "channel": channel_of(p),
            "order": [names[int(i)] for i in order if str(i).isdigit() and int(i) < len(names)],
            "where": where_now(events.get(p.id, []), conf, order),
            "joined": p.time_joined.isoformat(timespec="seconds") if p.time_joined else None,
            "minutes": int((now - p.time_joined).total_seconds() // 60) if p.time_joined else None,
            "last_action_s": int((now - last[p.id]).total_seconds()) if p.id in last else None,
        })
    return out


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
    in_progress: List[Participation] = []
    key = code_key()
    for p in parts:
        extra = extra_of(p)
        flag = flag_of(p)
        if flag:
            totals[flag] += 1
            flagged.append({"participation_id": p.id, "flag": flag, "channel": channel_of(p),
                            "preview": bool(extra.get("preview")), "code": code_of(p, key),
                            "joined": p.time_joined.isoformat(timespec="seconds") if p.time_joined else None,
                            "finished": p.time_finished is not None})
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
        slot = (_order_name(order, models) if order is not None else "not assigned yet", channel_of(p))
        cell = slots.setdefault(slot, {"completed": 0, "in_progress": 0, "abandoned": 0})
        cell[status] += 1
        if status == "in_progress":
            in_progress.append(p)
        if status != "completed":
            incomplete.append({
                "participation_id": p.id,
                "channel": channel_of(p),
                "joined": p.time_joined.isoformat(timespec="seconds") if p.time_joined else None,
                "minutes": round((now - p.time_joined).total_seconds() / 60.0, 1) if p.time_joined else None,
                "status": status,
                "order": slot[0],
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
            "flagged": flagged, "preview": preview, "live": live_rows(study, conf, in_progress, now)}
