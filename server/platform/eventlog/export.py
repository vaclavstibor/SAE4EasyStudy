"""Anonymised, versioned export of the event log and the derived tables.

``build_export`` returns ``{filename: bytes}``; ``zip_bytes`` packs them. Files:

* ``manifest.json``     export version, event schema versions, columns, counts, policy, and the study
  settings registered with ``register_manifest_setting`` (how the study was shown)
* ``events.csv`` / ``events.jsonl``   the complete ordered event log (one row per event)
* ``participants.csv``  one row per participation (timings, order, completeness)
* ``<table>.csv``       the derived tables registered with ``register_export_table``

Anonymisation: participant identifiers (participation id, uuid, e-mail, Prolific ids) are
replaced by random codes drawn at export time; the mapping exists only in memory and is
never written. With ``EXPORT_CODE_KEY`` the codes are an HMAC of the participation uuid
instead, so repeated exports of one study use the same codes (still no mapping on disk).
Free-text fields (see the data dictionary) are withheld unless ``include_free_text`` is
set after a review. ``anonymise=False`` is the raw admin export.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import zipfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import select

from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db

from . import schema
from .models import StudyCompleteness, StudyEvent

EXPORT_VERSION = 1
WITHHELD = "[withheld: free text]"

# table name -> spec; registered by plugins
_TABLES: Dict[str, dict] = {}


def register_export_table(
    name: str,
    *,
    parent: Optional[Tuple[str, str]] = None,
    free_text: Iterable[str] = (),
    drop: Iterable[str] = (),
) -> None:
    """Export a derived table.

    ``parent=(column, parent_table)`` for tables without ``participation_id``: their rows
    are selected through the parent table. ``free_text`` columns are withheld in an
    anonymised export; ``drop`` columns are never exported anonymised (e.g. duplicates of
    the event log that carry free text).
    """
    _TABLES[name] = {"parent": parent, "free_text": tuple(free_text), "drop": tuple(drop)}


def registered_tables() -> Dict[str, dict]:
    return dict(_TABLES)


# study setting -> (normaliser, meaning); registered by plugins. Only these settings reach the manifest: the settings
# also hold what must stay with the researcher (e.g. a completion code), so nothing is copied unless it is named here.
_MANIFEST_SETTINGS: Dict[str, Tuple[Callable[[Any], Any], str]] = {}


def register_manifest_setting(key: str, normalise: Callable[[Any], Any], doc: str = "") -> None:
    """Record one study setting in the manifest's ``study_settings`` (how the study was shown; no participant data).

    ``normalise`` gets the stored value (None when the setting is absent) and returns the value the app acts on, so
    the manifest says what participants saw, not what the form happened to store.
    """
    _MANIFEST_SETTINGS[key] = (normalise, doc)


def registered_manifest_settings() -> Dict[str, str]:
    """key -> meaning, for the data dictionary."""
    return {key: doc for key, (_normalise, doc) in _MANIFEST_SETTINGS.items()}


# manifest key -> (provider, meaning); registered by plugins. A provider returns a JSON-serialisable value that describes
# what produced the numbers (e.g. the hashes of the model files); a provider that fails leaves its key out.
_MANIFEST_SECTIONS: Dict[str, Tuple[Callable[[], Any], str]] = {}


def register_manifest_section(key: str, provider: Callable[[], Any], doc: str = "") -> None:
    """Add a top-level manifest key whose value ``provider()`` computes when the export is built."""
    _MANIFEST_SECTIONS[key] = (provider, doc)


def registered_manifest_sections() -> Dict[str, str]:
    """key -> meaning, for the data dictionary."""
    return {key: doc for key, (_provider, doc) in _MANIFEST_SECTIONS.items()}


def manifest_sections() -> Dict[str, Any]:
    out = {}
    for key, (provider, _doc) in sorted(_MANIFEST_SECTIONS.items()):
        try:
            out[key] = provider()
        except Exception as exc:  # noqa: BLE001 - an export must not fail because of a description
            out[key] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    return out


def manifest_settings(raw_settings: Any) -> Dict[str, Any]:
    """The registered settings of a study (its settings JSON text), normalised; unreadable settings count as absent."""
    try:
        settings = json.loads(raw_settings or "{}")
    except (TypeError, ValueError):
        settings = {}
    if not isinstance(settings, dict):
        settings = {}
    return {key: normalise(settings.get(key)) for key, (normalise, _doc) in sorted(_MANIFEST_SETTINGS.items())}


_ANSWER_FREE_KEY = re.compile(r"comment|text|free|open|feedback|other|why|reason|describe|suggest|note", re.I)
_SHORT_TOKEN = re.compile(r"^[\w .,'\-/+%]{1,40}$")


def redact_answers(answers: Any) -> Any:
    """Keep numbers and short choice-like answers, withhold what looks like free text."""
    if not isinstance(answers, dict):
        return WITHHELD if isinstance(answers, str) and answers else answers
    clean = {}
    for key, value in answers.items():
        if value is None or isinstance(value, (bool, int, float)):
            clean[key] = value
        elif (
            isinstance(value, str)
            and not _ANSWER_FREE_KEY.search(str(key))
            and _SHORT_TOKEN.match(value)
            and len(value.split()) <= 4
            and "@" not in value
        ):
            clean[key] = value
        else:
            clean[key] = WITHHELD
    return clean


def _redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return redact_answers(value)
    if isinstance(value, str) and value:
        return WITHHELD
    if isinstance(value, list) and value:
        return [WITHHELD if isinstance(v, str) else _redact_value(v) for v in value]
    return value


def withhold_keys(value: Any, keys: Iterable[str]) -> Any:
    """``value`` with every entry under one of ``keys`` (at any depth of dicts and lists) withheld (N-32)."""
    keys = set(keys)
    if isinstance(value, dict):
        return {
            k: (WITHHELD if v not in (None, "", [], {}) else v) if k in keys else withhold_keys(v, keys)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [withhold_keys(v, keys) for v in value]
    return value


def redact_payload(type_name: str, payload: dict) -> dict:
    """Withhold the free-text fields of an event payload (by the type's schema): whole fields marked free text,
    and inside structured fields the keys that hold the participant's words (``free_text_keys``)."""
    etype = schema.get(type_name)
    if etype is None:
        return payload
    out = dict(payload)
    for name in etype.free_text_fields:
        if name in out and out[name] is not None:
            out[name] = _redact_value(out[name])
    for name, keys in etype.free_text_parts.items():
        if name in out and out[name] is not None:
            out[name] = withhold_keys(out[name], keys)
    # open types may carry free text in extra fields: keep only fields the schema knows
    if etype.allow_extra:
        out = {k: (v if k in etype.fields else _redact_value(v)) for k, v in out.items()}
    return out


class _Coder:
    """participation -> code. Random per export, or HMAC-derived with a key."""

    def __init__(self, anonymise: bool, key: Optional[str]):
        self.anonymise = anonymise
        self.key = key.encode() if key else None
        self._codes: Dict[int, str] = {}
        self._used = set()

    def code(self, participation: Participation) -> str:
        if not self.anonymise:
            return str(participation.id)
        pid = participation.id
        if pid in self._codes:
            return self._codes[pid]
        if self.key:
            seed = (participation.uuid or "id:%s" % pid).encode()
            code = "P-" + hmac.new(self.key, seed, hashlib.sha256).hexdigest()[:10]
        else:
            code = "P-" + secrets.token_hex(5)
            while code in self._used:  # pragma: no cover - 2^40 space
                code = "P-" + secrets.token_hex(5)
        self._used.add(code)
        self._codes[pid] = code
        return code


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, datetime.datetime):
        return value.isoformat(timespec="milliseconds")
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _csv_bytes(columns: List[str], rows: Iterable[Iterable[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell(v) for v in row])
    return buf.getvalue().encode("utf-8")


EVENT_COLUMNS = [
    "participant_code", "seq", "event_id", "type", "schema_version", "source", "replayed",
    "server_ts", "client_ts", "client_seq", "study_id", "approach_id", "approach_index",
    "condition", "order_slot", "iteration", "payload",
]


# Time rule of the interface study (docs/PLAN.md, exclusions): total < 5 min or any block < 1 min.
MIN_TOTAL_SECONDS = 300
MIN_BLOCK_SECONDS = 60


def block_seconds(events: List[dict]) -> Dict[int, Optional[float]]:
    """Seconds spent in each block (approach), by approach_index, from one participant's events.

    A block runs from the first list shown in iteration 1 (after the goal page) to its
    ``approach-complete``; ``approach-started`` stands in when no list was logged. None when
    the block has no start or no end (the participant left in it).
    """
    first_list, started, ended = {}, {}, {}
    for e in sorted(events, key=lambda r: r["server_ts"] or datetime.datetime.min):
        i, ts = e.get("approach_index"), e.get("server_ts")
        if i is None or ts is None:
            continue
        if e["type"] == "recommendations-shown" and e.get("iteration") == 1:
            first_list.setdefault(i, ts)
        elif e["type"] == "approach-started":
            started.setdefault(i, ts)
        elif e["type"] == "approach-complete":
            ended[i] = ts
    out = {}
    for i in sorted(set(started) | set(first_list) | set(ended)):
        start, end = first_list.get(i) or started.get(i), ended.get(i)
        out[i] = round((end - start).total_seconds(), 3) if start and end else None
    return out


def time_excluded(duration_s: Optional[float], blocks: Dict[int, Optional[float]], n_blocks: int) -> Optional[bool]:
    """True when the time rule excludes the participant, None while it cannot be decided."""
    if duration_s is None:
        return None
    if duration_s < MIN_TOTAL_SECONDS:
        return True
    times = [blocks.get(i) for i in range(n_blocks)]
    if any(t is not None and t < MIN_BLOCK_SECONDS for t in times):
        return True
    return None if any(t is None for t in times) else False


def _extra(participation: Participation) -> dict:
    try:
        extra = json.loads(participation.extra_data) if participation.extra_data else {}
    except ValueError:
        return {}
    return extra if isinstance(extra, dict) else {}


def excluded_reason(participation: Participation) -> Optional[str]:
    """'test' (a test participant) or 'withdrawn' (consent withdrawn): left out of every export and count."""
    extra = _extra(participation)
    if extra.get("withdrawn"):
        return "withdrawn"
    if extra.get("test"):
        return "test"
    return None


def channel_of(participation: Participation) -> str:
    extra = _extra(participation)
    if extra.get("channel") in ("prolific", "direct"):
        return extra["channel"]
    return "prolific" if extra.get("PROLIFIC_PID") else "direct"


def repeat_entries(parts: List[Participation]) -> Dict[int, bool]:
    """participation id -> True when the same Prolific ID has an earlier participation in the study
    (pre-registered exclusion 1 keeps the first). Direct entries cannot be matched: False."""
    seen = set()
    out = {}
    for p in sorted(parts, key=lambda x: x.id):
        pid = _extra(p).get("PROLIFIC_PID") if channel_of(p) == "prolific" else None
        out[p.id] = bool(pid) and pid in seen
        if pid:
            seen.add(pid)
    return out


def check_outside_git(path: str) -> None:
    """Refuse to write identifiers into a git work tree unless git ignores the path."""
    import subprocess
    from pathlib import Path

    target = Path(path).resolve()
    for parent in [target.parent, *target.parent.parents]:
        if (parent / ".git").exists():
            res = subprocess.run(
                ["git", "-C", str(parent), "check-ignore", "-q", str(target)], capture_output=True
            )
            if res.returncode != 0:
                raise ValueError(
                    "%s is inside the git work tree %s and not ignored by git; write the ID map outside git"
                    % (target, parent)
                )
            return


ID_MAP_COLUMNS = [
    "participant_code", "channel", "prolific_pid", "prolific_study_id", "prolific_session_id", "direct_code",
]


def build_export(
    guid: str,
    *,
    anonymise: bool = True,
    include_free_text: bool = False,
    code_key: Optional[str] = None,
    id_map_path: Optional[str] = None,
    participation_ids: Optional[Iterable[int]] = None,
) -> Dict[str, bytes]:
    """The study's export as {filename: bytes}.

    Test participants and withdrawn participations are left out (excluded_reason). With ``id_map_path``
    (anonymised exports only) the map participant_code <-> Prolific ID / direct code of THIS export is
    written to that file, which must be outside git (check_outside_git); it never enters the export.
    ``participation_ids`` (the results page's download of one participant, 2026-11-28): the same files holding only
    the rows of these participations (every column computed as in the full export, ``repeat_entry`` included)."""
    study = UserStudy.query.filter(UserStudy.guid == guid).first()
    if study is None:
        raise LookupError("unknown study %r" % guid)
    if id_map_path and not anonymise:
        raise ValueError("an ID map only makes sense for an anonymised export")
    if id_map_path:
        check_outside_git(id_map_path)
    code_key = code_key if code_key is not None else os.environ.get("EXPORT_CODE_KEY")
    coder = _Coder(anonymise, code_key)
    redact = anonymise and not include_free_text
    all_parts = Participation.query.filter(Participation.user_study_id == study.id).order_by(Participation.id).all()
    parts = [p for p in all_parts if excluded_reason(p) is None]
    n_left_out = {
        reason: sum(1 for p in all_parts if excluded_reason(p) == reason) for reason in ("test", "withdrawn")
    }
    repeats = repeat_entries(parts)
    if participation_ids is not None:
        wanted = {int(i) for i in participation_ids}
        parts = [p for p in parts if p.id in wanted]
    by_id = {p.id: p for p in parts}
    codes = {p.id: coder.code(p) for p in parts}
    files: Dict[str, bytes] = {}
    columns: Dict[str, List[str]] = {}
    counts: Dict[str, int] = {}

    # --- events ---------------------------------------------------------------------------
    ev_rows = []
    type_counts: Dict[str, int] = {}
    ev_json = io.StringIO()
    q = (
        StudyEvent.query.filter(StudyEvent.participation_id.in_(list(by_id) or [-1]))
        .order_by(StudyEvent.participation_id, StudyEvent.seq)
    )
    events = []
    for e in q.yield_per(1000):
        payload = redact_payload(e.type, e.payload or {}) if redact else (e.payload or {})
        rec = {
            "participant_code": codes[e.participation_id],
            "seq": e.seq,
            "event_id": e.event_id,
            "type": e.type,
            "schema_version": e.schema_version,
            "source": e.source,
            "replayed": e.replayed,
            "server_ts": e.server_ts,
            "client_ts": e.client_ts,
            "client_seq": e.client_seq,
            "study_id": e.study_id,
            "approach_id": e.approach_id,
            "approach_index": e.approach_index,
            "condition": e.condition,
            "order_slot": e.order_slot,
            "iteration": e.iteration,
            "payload": payload,
        }
        events.append(rec)
        type_counts[e.type] = type_counts.get(e.type, 0) + 1
    # random participant order: the row order must not reveal who joined first
    events.sort(key=lambda r: (r["participant_code"], r["seq"]))
    for rec in events:
        ev_rows.append([rec[c] for c in EVENT_COLUMNS])
        ev_json.write(
            json.dumps({k: _cell(v) if k.endswith("_ts") else v for k, v in rec.items()}, ensure_ascii=False, default=str, sort_keys=True)
            + "\n"
        )
    files["events.csv"] = _csv_bytes(EVENT_COLUMNS, ev_rows)
    files["events.jsonl"] = ev_json.getvalue().encode("utf-8")
    columns["events.csv"] = EVENT_COLUMNS
    counts["events"] = len(events)

    # --- participants -----------------------------------------------------------------------
    checks = {
        c.participation_id: c
        for c in StudyCompleteness.query.filter(StudyCompleteness.participation_id.in_(list(by_id) or [-1]))
    }
    p_cols = [
        "participant_code", "joined_at", "finished_at", "duration_s", "language", "age_group",
        "gender", "education", "ml_familiar", "order_slot", "approach_order", "approach_labels",
        "complete", "missing", "n_events", "block_s", "time_excluded", "channel", "repeat_entry",
    ]
    if not anonymise:
        p_cols += ["participation_id", "uuid", "participant_email", "extra_data"]
    n_events = {}
    by_code = {}
    for rec in events:
        n_events[rec["participant_code"]] = n_events.get(rec["participant_code"], 0) + 1
        by_code.setdefault(rec["participant_code"], []).append(rec)
    try:
        n_blocks = max(1, len((json.loads(study.settings or "{}") or {}).get("models") or []))
    except (TypeError, ValueError):
        n_blocks = 1
    p_rows = []
    for p in parts:
        extra = _extra(p)
        chk = checks.get(p.id)
        dur = (p.time_finished - p.time_joined).total_seconds() if p.time_finished and p.time_joined else None
        blocks = block_seconds(by_code.get(codes[p.id], []))
        block_list = [blocks.get(i) for i in range(n_blocks)]
        row = [
            codes[p.id], p.time_joined, p.time_finished, dur, p.language, p.age_group, p.gender,
            p.education, p.ml_familiar, extra.get("assignment_slot"), extra.get("approach_order"),
            extra.get("approach_labels"), chk.complete if chk else None, chk.missing if chk else None,
            n_events.get(codes[p.id], 0), block_list, time_excluded(dur, blocks, n_blocks),
            channel_of(p), repeats.get(p.id, False),
        ]
        if not anonymise:
            row += [p.id, p.uuid, p.participant_email, p.extra_data]
        p_rows.append(row)
    p_rows.sort(key=lambda r: r[0])
    files["participants.csv"] = _csv_bytes(p_cols, p_rows)
    columns["participants.csv"] = p_cols
    counts["participants"] = len(p_rows)

    # --- derived tables ----------------------------------------------------------------------
    pids = list(by_id) or [-1]  # only the participations that are exported (no test, no withdrawn)
    for name, spec in sorted(_TABLES.items()):
        table = db.metadata.tables.get(name)
        if table is None:
            continue
        if spec["parent"]:
            pcol, ptable_name = spec["parent"]
            ptable = db.metadata.tables[ptable_name]
            where = table.c[pcol].in_(select(ptable.c.id).where(ptable.c.participation_id.in_(pids)))
        else:
            where = table.c.participation_id.in_(pids)
        drop = set(spec["drop"]) if anonymise else set()
        cols = [c.name for c in table.columns if c.name not in drop]
        rows = []
        for rec in db.session.execute(select(*[table.c[c] for c in cols]).where(where)).mappings():
            out = []
            for c in cols:
                v = rec[c]
                if c == "participation_id":
                    v = codes.get(v, "")
                elif redact and c in spec["free_text"]:
                    v = _redact_value(v)
                out.append(v)
            rows.append(out)
        # same random-order rule as events: sort by the first non-id content, not by DB order
        rows.sort(key=lambda r: json.dumps([_cell(x) for x in r], default=str))
        fname = "%s.csv" % name
        files[fname] = _csv_bytes(cols, rows)
        columns[fname] = cols
        counts[name] = len(rows)

    manifest = {
        "export_version": EXPORT_VERSION,
        "generated_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "anonymised": anonymise,
        "free_text": "included (reviewed)" if (not redact) else "withheld",
        "participant_codes": "hmac(EXPORT_CODE_KEY, uuid)" if (anonymise and code_key) else (
            "random per export" if anonymise else "raw participation ids"
        ),
        "event_schema_versions": {t.name: t.version for t in schema.all_types()},
        "event_counts_by_type": dict(sorted(type_counts.items())),
        "row_counts": counts,
        "left_out": n_left_out,
        "study_settings": manifest_settings(study.settings),
        "columns": columns,
        "ordering": "events: sorted by participant_code, seq (seq = write order; use server_ts "
        "for time order, replayed=true marks events restored from the outbox)",
        "dictionary": "docs/data-dictionary.md",
    }
    manifest.update(manifest_sections())
    files["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    if id_map_path:
        rows = []
        for p in parts:
            extra = _extra(p)
            rows.append([
                codes[p.id], channel_of(p), extra.get("PROLIFIC_PID"), extra.get("PROLIFIC_STUDY_ID"),
                extra.get("PROLIFIC_SESSION_ID"), extra.get("participant_code"),
            ])
        rows.sort(key=lambda r: r[0])
        with open(id_map_path, "wb") as fh:
            fh.write(_csv_bytes(ID_MAP_COLUMNS, rows))
    return files


def zip_bytes(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            zf.writestr(name, files[name])
    return buf.getvalue()
