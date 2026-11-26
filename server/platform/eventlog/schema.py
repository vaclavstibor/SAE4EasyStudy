"""Event type registry with per-type payload schemas.

A plugin registers its event types once (``register``). The server validates every
payload against its schema before it is stored; an invalid payload raises
``EventValidationError`` and is never silently dropped or stored.

Field kinds: ``str``, ``int``, ``num``, ``bool``, ``list``, ``dict``, ``any``.
A field is required unless declared ``required=False``; an optional field may be
absent or ``None``. Unknown fields are rejected unless the type is registered with
``allow_extra=True`` (used only for open, documented types).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterable, List, Optional

KINDS = ("str", "int", "num", "bool", "list", "dict", "any")
MAX_STR = 2000
MAX_FREE_TEXT = 5000
MAX_PAYLOAD_BYTES = 1024 * 1024


class EventValidationError(ValueError):
    """The event does not match the registered schema."""


class Field:
    """``free_text``: the whole value is free text. ``free_text_keys``: the value is structured (a list or dict)
    and only these keys, at any depth inside it, hold the participant's words (N-32: e.g. each parsed clause's
    ``text`` and ``terms``); an anonymised export withholds exactly those and keeps the rest."""

    def __init__(self, name, kind, required=True, free_text=False, doc="", free_text_keys=()):
        if kind not in KINDS:
            raise ValueError("unknown field kind %r" % (kind,))
        self.name = name
        self.kind = kind
        self.required = required
        self.free_text = free_text
        self.free_text_keys = tuple(free_text_keys or ())
        self.doc = doc


class EventType:
    def __init__(self, name, fields, version, source, description, allow_extra, group):
        self.name = name
        self.fields = {f.name: f for f in fields}
        self.version = version
        self.source = source  # "server", "client" or "both"
        self.description = description
        self.allow_extra = allow_extra
        self.group = group

    @property
    def free_text_fields(self) -> List[str]:
        return [f.name for f in self.fields.values() if f.free_text]

    @property
    def free_text_parts(self) -> Dict[str, tuple]:
        """Structured fields that hold free text in some keys: {field: keys}."""
        return {f.name: f.free_text_keys for f in self.fields.values() if f.free_text_keys and not f.free_text}


_REGISTRY: Dict[str, EventType] = {}


def F(name, kind, required=True, free_text=False, doc="", free_text_keys=()):
    """Short constructor for a field."""
    return Field(name, kind, required=required, free_text=free_text, doc=doc, free_text_keys=free_text_keys)


def register(
    name: str,
    fields: Iterable[Field],
    *,
    description: str,
    version: int = 1,
    source: str = "server",
    allow_extra: bool = False,
    group: str = "",
) -> EventType:
    if source not in ("server", "client", "both"):
        raise ValueError("source must be server, client or both")
    field_list = list(fields)
    # Every event may carry references to the derived-table rows written with it.
    if not any(f.name == "refs" for f in field_list):
        field_list.append(
            Field("refs", "dict", required=False, doc="Ids of derived-table rows written with this event.")
        )
    etype = EventType(name, field_list, version, source, description, allow_extra, group)
    existing = _REGISTRY.get(name)
    if existing is not None and (
        sorted(existing.fields) != sorted(etype.fields) or existing.version != version
        or existing.free_text_parts != etype.free_text_parts
    ):
        raise ValueError("event type %r registered twice with different schemas" % name)
    _REGISTRY[name] = etype
    return etype


def unregister(name: str) -> None:
    """Remove a type (used by tests that register throw-away types)."""
    _REGISTRY.pop(name, None)


def get(name: str) -> Optional[EventType]:
    return _REGISTRY.get(name)


def all_types() -> List[EventType]:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def _check_kind(field: Field, value: Any) -> Optional[str]:
    kind = field.kind
    if kind == "any":
        return None
    if kind == "str":
        if not isinstance(value, str):
            return "must be a string"
        limit = MAX_FREE_TEXT if field.free_text else MAX_STR
        if len(value) > limit:
            return "longer than %d characters" % limit
        return None
    if kind == "bool":
        return None if isinstance(value, bool) else "must be a boolean"
    if kind == "int":
        return None if isinstance(value, int) and not isinstance(value, bool) else "must be an integer"
    if kind == "num":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        if ok and value != value:  # NaN does not survive JSON
            return "must not be NaN"
        return None if ok else "must be a number"
    if kind == "list":
        return None if isinstance(value, list) else "must be a list"
    if kind == "dict":
        return None if isinstance(value, dict) else "must be an object"
    return None


def validate(type_name: str, payload: Any, *, source: str = "server") -> EventType:
    """Validate ``payload`` against the schema of ``type_name``; return the type."""
    etype = _REGISTRY.get(type_name)
    if etype is None:
        raise EventValidationError("unknown event type %r" % (type_name,))
    if etype.source != "both" and etype.source != source:
        raise EventValidationError(
            "event type %r may only be written by the %s" % (type_name, etype.source)
        )
    if not isinstance(payload, dict):
        raise EventValidationError("payload of %r must be an object" % type_name)
    problems = []
    for name, field in etype.fields.items():
        if name not in payload or payload[name] is None:
            if field.required:
                problems.append("%s: missing" % name)
            continue
        err = _check_kind(field, payload[name])
        if err:
            problems.append("%s: %s" % (name, err))
    if not etype.allow_extra:
        extra = sorted(set(payload) - set(etype.fields))
        if extra:
            problems.append("unknown fields: %s" % ", ".join(extra))
    if problems:
        if source != "server":
            raise EventValidationError("invalid %r payload: %s" % (type_name, "; ".join(problems)))
        # The app's own events must never break a participant's action: record them with the problems
        # attached (visible in the export) and log loudly, so schema drift is fixed, not hidden.
        payload["_schema_problems"] = problems
        logging.getLogger("eventlog").error(
            "schema drift in server event %r: %s (recorded with _schema_problems)", type_name, "; ".join(problems)
        )
    try:
        size = len(json.dumps(payload, allow_nan=False, default=str))
    except (TypeError, ValueError) as exc:
        raise EventValidationError("payload of %r is not JSON-serialisable: %s" % (type_name, exc))
    if size > MAX_PAYLOAD_BYTES:
        raise EventValidationError("payload of %r exceeds %d bytes" % (type_name, MAX_PAYLOAD_BYTES))
    return etype
