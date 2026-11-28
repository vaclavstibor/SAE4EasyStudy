"""Each pick and un-pick of the movie-picking page as an ``elicitation-pick`` event (2026-11-28).

The page reports every change to /utils/selected-item and /utils/deselected-item (the platform's interaction
routes, which keep their own Interaction rows); this listener adds the pick to the steering plugin's event log, in
order, with the movie id and the number of movies picked after the change. Only participations of a steering study
are logged; a failure is logged and never reaches the participant.
"""

from __future__ import annotations

import logging

from flask import session

LOG = logging.getLogger(__name__)


def _movie_of(item: dict):
    """(movie_id, catalogue index) of the page's item; the page sends the catalogue index as movie.idx."""
    movie = (item or {}).get("movie") or {}
    try:
        idx = int(movie.get("idx"))
    except (TypeError, ValueError):
        return None, None
    from server.plugins.utils.data_loading import load_ml_dataset

    movie_id = load_ml_dataset().movie_index_to_id.get(idx)
    return (int(movie_id) if movie_id is not None else idx), idx


def on_item(action: str, payload: dict) -> None:
    participation_id = session.get("participation_id")
    if not participation_id:
        return
    from server.platform.persistence.base_models import Participation, UserStudy

    from ..constants import PLUGIN_NAME
    from . import audit

    participation = Participation.query.filter(Participation.id == int(participation_id)).first()
    study = UserStudy.query.filter(UserStudy.id == participation.user_study_id).first() if participation else None
    if study is None or study.parent_plugin != PLUGIN_NAME:
        return
    item = payload.get("selected_item") if action == "select" else payload.get("deselected_item")
    movie_id, idx = _movie_of(item)
    if movie_id is None:
        LOG.warning("elicitation pick without a movie index: %s", str(item)[:200])
        return
    selected = payload.get("selected_items")
    audit.record_elicitation_pick(
        movie_id,
        action,
        participation_id=int(participation_id),
        selected_count=len(selected) if isinstance(selected, list) else None,
        movie_index=idx,
    )


def install() -> None:
    from server.plugins.utils.interaction_routes import register_item_listener

    register_item_listener(on_item)
