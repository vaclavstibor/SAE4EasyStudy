"""Live counters for the admin view: events per minute, write errors, incomplete participations.

Everything is derived from durable state (the database and the error/outbox files), so the
numbers are right with several worker processes.
"""

from __future__ import annotations

import datetime
import json
from typing import Optional

from sqlalchemy import func

from server.platform.persistence.base_models import Participation
from server.platform.persistence.db import db

from . import outbox
from .models import StudyCompleteness, StudyEvent

DROPOUT_AFTER = datetime.timedelta(hours=3)


def _flagged(extra_data) -> bool:
    try:
        extra = json.loads(extra_data) if extra_data else {}
    except ValueError:
        return False
    return isinstance(extra, dict) and bool(extra.get("test") or extra.get("withdrawn"))


def snapshot(study_id: Optional[int] = None, now: Optional[datetime.datetime] = None) -> dict:
    now = now or datetime.datetime.utcnow()

    def events_since(delta):
        q = db.session.query(func.count(StudyEvent.id)).filter(StudyEvent.server_ts >= now - delta)
        if study_id is not None:
            q = q.filter(StudyEvent.study_id == study_id)
        return q.scalar() or 0

    last_minute = events_since(datetime.timedelta(minutes=1))
    last_5 = events_since(datetime.timedelta(minutes=5))
    total_q = db.session.query(func.count(StudyEvent.id))
    last_q = db.session.query(func.max(StudyEvent.server_ts))
    if study_id is not None:
        total_q = total_q.filter(StudyEvent.study_id == study_id)
        last_q = last_q.filter(StudyEvent.study_id == study_id)
    last_ts = last_q.scalar()

    parts = db.session.query(
        Participation.id, Participation.time_joined, Participation.time_finished, Participation.extra_data
    )
    if study_id is not None:
        parts = parts.filter(Participation.user_study_id == study_id)
    finished = in_progress = abandoned = 0
    ids = []
    for pid, joined, done, extra_data in parts:
        if _flagged(extra_data):  # test and withdrawn participations are never counted
            continue
        ids.append(pid)
        if done is not None:
            finished += 1
        elif joined is not None and now - joined > DROPOUT_AFTER:
            abandoned += 1
        else:
            in_progress += 1
    bad = 0
    if ids:
        bad = (
            db.session.query(func.count(StudyCompleteness.participation_id))
            .filter(StudyCompleteness.participation_id.in_(ids), StudyCompleteness.complete.is_(False))
            .scalar()
            or 0
        )
    return {
        "now": now.isoformat(timespec="seconds"),
        "events_last_minute": last_minute,
        "events_per_minute_5min": round(last_5 / 5.0, 2),
        "events_total": total_q.scalar() or 0,
        "last_event_age_s": round((now - last_ts).total_seconds()) if last_ts else None,
        "write_errors_last_hour": outbox.count_errors(now - datetime.timedelta(hours=1)),
        "write_errors_total": outbox.count_errors(datetime.datetime(2000, 1, 1)),
        "outbox_backlog": outbox.backlog(),
        "participations": len(ids),
        "finished": finished,
        "in_progress": in_progress,
        "abandoned": abandoned,
        "incomplete_finished": bad,
        "database": db.engine.url.get_backend_name(),
    }
