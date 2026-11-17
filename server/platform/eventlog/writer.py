"""Write path of the event log: build, validate, stage, commit (or outbox), ingest.

Server-side writers call ``stage`` inside ``transaction()``, so that a state change
and its event commit together. If the commit fails with a database error the
transaction is rolled back and the staged events go to the outbox file, from where
``replay_outbox`` restores them. Browser batches go through ``ingest``.
"""

from __future__ import annotations

import datetime
import logging
import math
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from server.platform.persistence.base_models import Participation
from server.platform.persistence.db import db

from . import outbox, schema
from .models import StudyEvent, StudyEventCounter
from .schema import EventValidationError

LOG = logging.getLogger("eventlog")
PENDING_KEY = "eventlog_pending"
DEPTH_KEY = "eventlog_depth"

ENVELOPE_FIELDS = (
    "event_id",
    "participation_id",
    "type",
    "source",
    "schema_version",
    "payload",
    "study_id",
    "approach_id",
    "condition",
    "order_slot",
    "approach_index",
    "iteration",
    "client_ts",
    "client_seq",
    "server_ts",
    "replayed",
)


class EventWriteError(RuntimeError):
    """Neither the database nor the outbox file could take the event."""


def utcnow() -> datetime.datetime:
    return datetime.datetime.utcnow()


def json_safe(value: Any) -> Any:
    """Make ``value`` JSON-clean: numpy scalars, sets, datetimes, NaN/inf, odd keys."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in value]
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    item = getattr(value, "item", None)  # numpy scalar
    if callable(item):
        try:
            return json_safe(item())
        except Exception:  # pragma: no cover
            pass
    tolist = getattr(value, "tolist", None)  # numpy array
    if callable(tolist):
        return json_safe(tolist())
    return str(value)


def to_datetime(value: Any) -> Optional[datetime.datetime]:
    """Parse a datetime, ISO string or epoch milliseconds to naive UTC; else None."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime.datetime):
        dt = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.datetime.utcfromtimestamp(float(value) / 1000.0)
        except (OverflowError, OSError, ValueError):
            return None
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt


def build_envelope(
    type: str,
    payload: Optional[dict],
    *,
    participation_id: int,
    event_id: Optional[str] = None,
    source: str = "server",
    study_id: Optional[int] = None,
    approach_id: Optional[str] = None,
    condition: Optional[str] = None,
    order_slot: Optional[int] = None,
    approach_index: Optional[int] = None,
    iteration: Optional[int] = None,
    client_ts: Any = None,
    client_seq: Optional[int] = None,
    server_ts: Optional[datetime.datetime] = None,
) -> dict:
    """Validate and return a JSON-clean envelope. Raises ``EventValidationError``."""
    if not participation_id:
        raise EventValidationError("event without participation_id")
    payload = json_safe(payload or {})
    etype = schema.validate(type, payload, source=source)
    event_id = str(event_id) if event_id else uuid.uuid4().hex
    if len(event_id) > 64:
        raise EventValidationError("event_id longer than 64 characters")
    ctime = to_datetime(client_ts)
    return {
        "event_id": event_id,
        "participation_id": int(participation_id),
        "type": type,
        "source": source,
        "schema_version": etype.version,
        "payload": payload,
        "study_id": study_id,
        "approach_id": approach_id,
        "condition": condition,
        "order_slot": order_slot,
        "approach_index": approach_index,
        "iteration": iteration,
        "client_ts": ctime.isoformat() if ctime else None,
        "client_seq": client_seq,
        "server_ts": (server_ts or utcnow()).isoformat(),
        "replayed": False,
    }


# --- transactional staging -------------------------------------------------------------


def _next_seq(session, participation_id: int) -> int:
    stmt = (
        update(StudyEventCounter)
        .where(StudyEventCounter.participation_id == participation_id)
        .values(last_seq=StudyEventCounter.last_seq + 1)
    )
    if session.execute(stmt).rowcount == 0:
        session.add(StudyEventCounter(participation_id=participation_id, last_seq=1))
        session.flush()
        return 1
    return int(
        session.query(StudyEventCounter.last_seq)
        .filter(StudyEventCounter.participation_id == participation_id)
        .scalar()
    )


def ensure_counter(participation_id: int, session=None) -> None:
    """Create the seq counter row now, so that the first events do not race on it."""
    session = session or db.session
    if session.get(StudyEventCounter, participation_id) is None:
        session.add(StudyEventCounter(participation_id=participation_id, last_seq=0))
        session.flush()


def _insert(session, env: dict):
    """Insert one envelope in the open transaction. Returns (row, 'inserted'|'duplicate')."""
    existing = (
        session.query(StudyEvent)
        .filter(
            StudyEvent.participation_id == env["participation_id"],
            StudyEvent.event_id == env["event_id"],
        )
        .first()
    )
    if existing is not None:
        return existing, "duplicate"
    row = StudyEvent(
        event_id=env["event_id"],
        participation_id=env["participation_id"],
        study_id=env.get("study_id"),
        approach_id=env.get("approach_id"),
        condition=env.get("condition"),
        order_slot=env.get("order_slot"),
        approach_index=env.get("approach_index"),
        iteration=env.get("iteration"),
        seq=_next_seq(session, env["participation_id"]),
        client_seq=env.get("client_seq"),
        client_ts=to_datetime(env.get("client_ts")),
        server_ts=to_datetime(env.get("server_ts")) or utcnow(),
        type=env["type"],
        schema_version=env.get("schema_version") or 1,
        source=env.get("source") or "server",
        replayed=bool(env.get("replayed")),
        payload=env.get("payload") or {},
    )
    session.add(row)
    session.flush()
    return row, "inserted"


def stage(env: dict, session=None):
    """Add the event to the caller's open transaction (flushed, not committed).

    The envelope is remembered first, so that it still reaches the outbox when the
    insert itself fails. Use inside ``transaction()``.
    """
    session = session or db.session
    session.info.setdefault(PENDING_KEY, []).append(env)
    row, _ = _insert(session, env)
    return row


@contextmanager
def transaction(session=None):
    """One database transaction whose events are never lost.

    Everything done on the session inside the block, including ``stage`` calls, is
    committed at the end of the outermost block, or rolled back as a whole. If the
    database fails (``SQLAlchemyError``) the staged events are written to the outbox
    instead, the failure is logged and counted, and ``transaction`` returns normally with
    ``tx.committed`` False. Any other exception rolls back and propagates. If the outbox
    is not writable either, ``EventWriteError`` is raised.
    """
    session = session or db.session
    depth = session.info.get(DEPTH_KEY, 0)
    tx = _Tx()
    if depth:  # nested: the outermost block commits
        session.info[DEPTH_KEY] = depth + 1
        try:
            yield tx
        finally:
            session.info[DEPTH_KEY] = depth
        return
    session.info[DEPTH_KEY] = 1
    session.info.pop(PENDING_KEY, None)
    try:
        yield tx
        session.commit()
        tx.committed = True
    except SQLAlchemyError as exc:
        pending = list(session.info.get(PENDING_KEY, []))
        session.rollback()
        _divert_to_outbox(pending, exc)
    except BaseException:
        session.rollback()
        raise
    finally:
        session.info.pop(DEPTH_KEY, None)
        session.info.pop(PENDING_KEY, None)


class _Tx:
    committed = False


def _divert_to_outbox(envelopes: List[dict], exc: Exception) -> None:
    LOG.error("event write failed (%s); %d event(s) go to the outbox", exc, len(envelopes))
    outbox.note_error(type(exc).__name__, str(exc), len(envelopes))
    try:
        outbox.append(envelopes)
    except OSError as os_exc:
        LOG.critical("outbox write failed too: %s", os_exc)
        raise EventWriteError("database and outbox both failed: %s" % os_exc) from exc


# --- batch ingestion (browser events, outbox replay) -------------------------------------


def _ingest_transaction(envelopes: List[dict]) -> List[str]:
    session = db.session
    outcomes = []
    try:
        for env in envelopes:
            outcomes.append(_insert(session, env)[1])
        session.commit()
    except Exception:
        session.rollback()
        raise
    return outcomes


def ingest(envelopes: Iterable[dict]) -> List[str]:
    """Store validated envelopes; idempotent on (participation_id, event_id).

    Returns one outcome per envelope: ``inserted`` or ``duplicate``. Database errors
    propagate (see ``ingest_or_outbox``). Two writers inserting the same event at the
    same moment are resolved by the unique key: the loser re-checks and reports
    ``duplicate``.
    """
    envelopes = list(envelopes)
    if not envelopes:
        return []
    known = {
        pid
        for (pid,) in db.session.query(Participation.id).filter(
            Participation.id.in_({e["participation_id"] for e in envelopes})
        )
    }
    for env in envelopes:
        if env["participation_id"] not in known:
            raise EventValidationError("unknown participation %s" % env["participation_id"])
    try:
        return _ingest_transaction(envelopes)
    except IntegrityError:
        # A concurrent writer won a unique key (same event, or the first counter row).
        outcomes = []
        for env in envelopes:
            for attempt in (1, 2):
                try:
                    outcomes.extend(_ingest_transaction([env]))
                    break
                except IntegrityError:
                    if attempt == 2:
                        raise
        return outcomes


def ingest_or_outbox(envelopes: Iterable[dict]) -> Dict[str, int]:
    """``ingest`` that falls back to the outbox on a database error."""
    envelopes = list(envelopes)
    try:
        outcomes = ingest(envelopes)
    except EventValidationError:
        raise
    except SQLAlchemyError as exc:
        db.session.rollback()
        _divert_to_outbox(envelopes, exc)
        return {"inserted": 0, "duplicate": 0, "queued": len(envelopes)}
    return {
        "inserted": outcomes.count("inserted"),
        "duplicate": outcomes.count("duplicate"),
        "queued": 0,
    }


def replay_outbox(path=None) -> Dict[str, int]:
    """Insert the outbox lines again (idempotent). Returns counters."""

    def _one(env: dict) -> str:
        env = dict(env)
        env["replayed"] = True
        if not env.get("participation_id") or not env.get("type"):
            raise EventValidationError("outbox line without participation_id or type")
        schema.validate(env["type"], env.get("payload"), source=env.get("source", "server"))
        return ingest([env])[0]

    return outbox.replay(_one, path)
