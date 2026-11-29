"""EasyStudy-native interaction route handlers.

These endpoints back the participant-flow JS (selected-item, deselected-item,
changed-viewport, loaded-page, on-input, on-message). They write to the
EasyStudy-native `Interaction` and `Message` tables, which are the logging
surface used by fastcompare and any future upstream plugin.

The SAE Steering plugin does not call any handler here; its analytics read
typed tables in :mod:`server.plugins.steering.persistence.models`.
"""

from __future__ import annotations

import datetime
import json

import flask
from flask import request

from server.platform.persistence.base_models import Interaction, Participation
from server.platform.persistence.db import db

from .interaction_logging import log_message

NOISY_INPUT_TYPES = {"mouse-enter", "mouse-leave"}


def strip_viewport_items(payload):
    if not isinstance(payload, dict):
        return payload
    context = payload.get("context")
    if isinstance(context, dict):
        extra = context.get("extra")
        if isinstance(extra, dict) and "items" in extra:
            items = extra.get("items")
            if isinstance(items, list):
                extra["items_count"] = len(items)
            extra.pop("items", None)
    return payload


def persist_interaction(interaction_type: str, data):
    participation_id = flask.session.get("participation_id")
    if participation_id is None:
        return "no-participation", 204

    interaction = Interaction(
        participation=participation_id,
        interaction_type=interaction_type,
        time=datetime.datetime.utcnow(),
        data=json.dumps(data, ensure_ascii=False),
    )
    db.session.add(interaction)
    db.session.commit()
    return "OK", 200


def changed_viewport():
    body, status = persist_interaction("changed-viewport", strip_viewport_items(request.get_json()))
    return body, status


# Listeners for the picks of the movie-picking page: fn(action, payload) with action "select" or "deselect" and the
# page's payload. A plugin registers one to put each pick into its own event log (the steering plugin:
# service/elicitation_hooks.py; 2026-11-28). A failing listener never fails the page's request.
ITEM_LISTENERS = []


def register_item_listener(fn):
    if fn not in ITEM_LISTENERS:
        ITEM_LISTENERS.append(fn)


def _notify_item_listeners(action, payload):
    import logging

    for fn in list(ITEM_LISTENERS):
        try:
            fn(action, payload if isinstance(payload, dict) else {})
        except Exception:  # pragma: no cover - logged, never raised to the participant
            logging.getLogger(__name__).exception("item listener failed")


def selected_item():
    payload = request.get_json()
    body, status = persist_interaction("selected-item", payload)
    _notify_item_listeners("select", payload)
    return body, status


def deselected_item():
    payload = request.get_json()
    body, status = persist_interaction("deselected-item", payload)
    _notify_item_listeners("deselect", payload)
    return body, status


def loaded_page():
    body, status = persist_interaction("loaded-page", request.get_json())
    return body, status


def on_input():
    payload = request.get_json() or {}
    input_type = payload.get("input_type") if isinstance(payload, dict) else None
    if input_type in NOISY_INPUT_TYPES:
        return "filtered", 204
    body, status = persist_interaction("on-input", payload)
    return body, status


#: the largest message /on-message stores. The pages' own messages (static/message_reporting.js: the shared join
#: page's screen-size error with the participant's join fields and screen sizes, layoutshuffling's "Attempt to
#: navigate back") are a few hundred bytes, under 2 KB with a long address.
MAX_MESSAGE_BYTES = 16 * 1024


def on_message():
    """A page's message (an error it met) for the participant's own participation (2026-11-29: only from a session
    that has a participation, at most MAX_MESSAGE_BYTES; before, anyone could store messages of any size)."""
    participation_id = flask.session.get("participation_id")
    if participation_id is None:
        return "no-participation", 204
    if request.content_length is None or request.content_length > MAX_MESSAGE_BYTES:
        return "message too large", 413
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return "expected a JSON object", 400
    participation = Participation.query.filter(Participation.id == participation_id).first()
    if participation is None:
        return "no-participation", 204
    payload.pop("participation_id", None)  # the message's participation is the session's
    log_message(participation.id, **payload)
    return "OK"


def register_interaction_routes(blueprint):
    blueprint.add_url_rule("/changed-viewport", view_func=changed_viewport, methods=["POST"])
    blueprint.add_url_rule("/selected-item", view_func=selected_item, methods=["POST"])
    blueprint.add_url_rule("/deselected-item", view_func=deselected_item, methods=["POST"])
    blueprint.add_url_rule("/loaded-page", view_func=loaded_page, methods=["POST"])
    blueprint.add_url_rule("/on-input", view_func=on_input, methods=["POST"])
    blueprint.add_url_rule("/on-message", view_func=on_message, methods=["POST"])
