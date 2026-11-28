"""HTTP ingestion of browser events: ``POST /eventlog/ingest``.

The browser queue (``static/eventlog.js``) sends batches; every event carries a client
UUID, so a retry or a beacon sent twice stores one row. The answer lists the event ids
that are now safe on the server (stored, duplicate, or durably queued in the outbox) and
the ones rejected for good, so the client knows what to forget.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional

from flask import Blueprint, jsonify, request, session
from flask_wtf.csrf import validate_csrf
from markupsafe import Markup
from wtforms import ValidationError

from server.platform.auth.access import JSON, PAGE, by_guid_arg, is_admin, study_required
from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import csrf, db

from . import outbox
from .schema import EventValidationError
from .writer import EventWriteError, build_envelope, ingest_or_outbox, replay_outbox

LOG = logging.getLogger("eventlog.routes")

MAX_EVENTS_PER_BATCH = 200
MAX_BODY_BYTES = 512 * 1024
REPLAY_EVERY_S = 30.0

bp = Blueprint(
    "eventlog",
    __name__,
    url_prefix="/eventlog",
    static_folder=str(Path(__file__).resolve().parent / "static"),
)

# plugin name -> fn(participation, flask_session) -> dict with any of
# approach_index, approach_id, condition, order_slot, iteration (server-side defaults).
_CONTEXT_RESOLVERS: Dict[str, Callable] = {}
_REPLAY_LOCK = threading.Lock()
_last_replay = [0.0]


# plugin name -> fn(guid, recheck) -> list of dicts (participation_id, complete, missing, ...)
_COMPLETENESS_PROVIDERS: Dict[str, Callable] = {}


def register_context_resolver(plugin_name: str, fn: Callable) -> None:
    _CONTEXT_RESOLVERS[plugin_name] = fn


def register_completeness_provider(plugin_name: str, fn: Callable) -> None:
    _COMPLETENESS_PROVIDERS[plugin_name] = fn


def _context_for(participation: Participation) -> dict:
    study = db.session.get(UserStudy, participation.user_study_id)
    ctx = {"study_id": participation.user_study_id}
    resolver = _CONTEXT_RESOLVERS.get(study.parent_plugin) if study is not None else None
    if resolver is not None:
        try:
            ctx.update({k: v for k, v in (resolver(participation, session) or {}).items()})
        except Exception:  # context is best effort; the event itself must still be stored
            LOG.exception("context resolver failed")
    return ctx


def _maybe_replay() -> None:
    """Opportunistic outbox replay, at most every REPLAY_EVERY_S seconds per process."""
    if time.time() - _last_replay[0] < REPLAY_EVERY_S or outbox.backlog() == 0:
        return
    if not _REPLAY_LOCK.acquire(blocking=False):
        return
    try:
        _last_replay[0] = time.time()
        stats = replay_outbox()
        LOG.info("outbox replay: %s", stats)
    except Exception:
        LOG.exception("outbox replay failed")
    finally:
        _REPLAY_LOCK.release()


def _int_or_none(value) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@bp.route("/ingest", methods=["POST"])
def ingest_events():
    participation_id = session.get("participation_id")
    if not participation_id:
        return jsonify({"status": "no-participation"}), 401
    if request.content_length is not None and request.content_length > MAX_BODY_BYTES:
        return jsonify({"status": "error", "message": "body too large"}), 413
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("events"), list):
        return jsonify({"status": "error", "message": "expected {events: [...]}"}), 400
    try:  # a beacon cannot set headers, so the token travels in the body
        validate_csrf(body.get("csrf_token") or request.headers.get("X-CSRFToken"))
    except ValidationError as exc:
        return jsonify({"status": "error", "message": "csrf: %s" % exc}), 400
    raw_events = body["events"]
    if len(raw_events) > MAX_EVENTS_PER_BATCH:
        return jsonify({"status": "error", "message": "too many events"}), 413
    participation = db.session.get(Participation, int(participation_id))
    if participation is None:
        return jsonify({"status": "no-participation"}), 401
    ctx = _context_for(participation)

    acked, rejected, envelopes = [], [], []
    for item in raw_events:
        event_id = item.get("event_id") if isinstance(item, dict) else None
        try:
            if not isinstance(item, dict):
                raise EventValidationError("event must be an object")
            if not event_id:
                raise EventValidationError("event_id is required")
            envelopes.append(
                build_envelope(
                    str(item.get("type") or ""),
                    item.get("payload") if item.get("payload") is not None else {},
                    participation_id=participation.id,
                    event_id=str(event_id),
                    source="client",
                    study_id=ctx.get("study_id"),
                    approach_id=ctx.get("approach_id"),
                    condition=ctx.get("condition"),
                    order_slot=ctx.get("order_slot"),
                    # what the page knew when the event happened beats the session now
                    approach_index=_int_or_none(item.get("approach_index"))
                    if _int_or_none(item.get("approach_index")) is not None
                    else ctx.get("approach_index"),
                    iteration=_int_or_none(item.get("iteration"))
                    if _int_or_none(item.get("iteration")) is not None
                    else ctx.get("iteration"),
                    client_ts=item.get("client_ts"),
                    client_seq=_int_or_none(item.get("client_seq")),
                )
            )
        except EventValidationError as exc:
            LOG.warning("client event rejected (%s): %s", event_id, exc)
            rejected.append({"event_id": event_id, "error": str(exc)})
    try:
        result = ingest_or_outbox(envelopes)
    except EventValidationError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except EventWriteError:
        # Neither database nor outbox took the batch: tell the client to retry later.
        return jsonify({"status": "error", "message": "storage unavailable"}), 503
    acked = [e["event_id"] for e in envelopes]
    _maybe_replay()
    status = 200 if (acked or not rejected) else 400
    return (
        jsonify(
            {
                "status": "ok" if acked or not rejected else "rejected",
                "acked": acked,
                "rejected": rejected,
                "inserted": result["inserted"],
                "duplicate": result["duplicate"],
                "queued": result["queued"],
            }
        ),
        status,
    )


@bp.route("/admin/status/<guid>")
@study_required(JSON, by_guid_arg(), "study not found")
def admin_status(guid):
    """Live counters and the per-participation completeness verdicts of one study (its creator, administrators)."""
    from . import monitor

    study = UserStudy.query.filter(UserStudy.guid == guid).first()
    if study is None:
        return jsonify({"error": "study not found"}), 404
    provider = _COMPLETENESS_PROVIDERS.get(study.parent_plugin)
    rows = []
    if provider is not None:
        try:
            rows = provider(guid, request.args.get("recheck") == "1")
        except Exception:
            LOG.exception("completeness provider failed")
            return jsonify({"error": "completeness check failed"}), 500
    snap = monitor.snapshot(study.id)
    # test and withdrawn participations are never counted (export.excluded_reason)
    from .export import excluded_reason

    flagged = {
        p.id for p in Participation.query.filter(Participation.user_study_id == study.id) if excluded_reason(p)
    }
    rows = [r for r in rows if r["participation_id"] not in flagged]
    snap["participants"] = [
        {
            "participation_id": r["participation_id"],
            "complete": r["complete"],
            "finished": r.get("finished"),
            "missing": r["missing"],
            "events": sum((r.get("counts") or {}).values()),
        }
        for r in rows
    ]
    snap["incomplete_participations"] = sum(1 for r in rows if not r["complete"] and r.get("finished"))
    return jsonify(snap)


@bp.route("/admin/export/<guid>")
@study_required(PAGE, by_guid_arg())
def admin_export(guid):
    """Versioned export of one study (its creator, administrators). Anonymised by default; ``raw=1`` (admin only)
    keeps participant identifiers and must stay outside git; ``free_text=1`` includes free text
    in an anonymised export and is meant for use after a privacy review."""
    from flask import Response

    from . import export

    raw = request.args.get("raw") == "1"
    if raw and not is_admin():
        return jsonify({"error": "the raw export is for administrators"}), 403
    try:
        files = export.build_export(
            guid,
            anonymise=not raw,
            include_free_text=request.args.get("free_text") == "1",
        )
    except LookupError:
        return jsonify({"error": "study not found"}), 404
    name = "study_%s_%s_export_v%d.zip" % (guid, "raw" if raw else "anon", export.EXPORT_VERSION)
    response = Response(export.zip_bytes(files), mimetype="application/zip")
    response.headers["Content-Disposition"] = "attachment; filename=%s" % name
    return response


csrf.exempt(ingest_events)  # token is checked above (header or body), beacons cannot send headers


def eventlog_snippet(page: str = "") -> Markup:
    """Script tag that loads the browser queue; call from a template as ``eventlog_snippet()``."""
    from flask import url_for
    from flask_wtf.csrf import generate_csrf
    from markupsafe import escape

    return Markup(
        '<script src="%s" data-ingest-url="%s" data-csrf="%s" data-page="%s" defer></script>'
        % (
            escape(url_for("eventlog.static", filename="eventlog.js")),
            escape(url_for("eventlog.ingest_events")),
            escape(generate_csrf()),
            escape(page),
        )
    )


def init_app(app) -> None:
    app.register_blueprint(bp)
    app.jinja_env.globals["eventlog_snippet"] = eventlog_snippet
    app.config.setdefault("EVENT_OUTBOX_PATH", str(outbox.default_path()))
    from . import scheduler

    scheduler.start()  # no-op unless BACKUP_INTERVAL_MINUTES is set
    try:  # leftovers of a previous run (crash, DB outage) are restored at startup
        with app.app_context():
            stats = replay_outbox()
            if any(stats.values()):
                LOG.info("outbox replay at startup: %s", stats)
    except Exception:
        LOG.exception("outbox replay at startup failed")
