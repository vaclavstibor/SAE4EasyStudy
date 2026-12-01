"""Recall aid of the final page: each block's label, goal and a thumbnail of its last list (the list on screen at the
finish when the block ended early, 2026-12-01).

The two blocks are some minutes apart by the time the participant compares them; the aid
shows what they asked for and what they got in each. ``render_recall_html`` is pure (it
escapes every value); ``load_blocks`` reads the last recommendation list per block.
"""

from __future__ import annotations

import html
import re
from typing import Dict, List

from ..persistence.models import SaeRecommendationItem, SaeRecommendationSet, SaeSteeringEvent

THUMBNAILS_PER_BLOCK = 10

#: How each block was steered, one neutral line per control (study option ``recall_steering_line``; the same kind of
#: fact for every condition, naming none as new).
STEERING_LINES = {
    "sliders": "You steered by moving sliders.",
    "text": "You steered by typing a request.",
    "examples": "You steered by marking movies as more or less like this.",
}


def steering_line(control: str) -> str:
    """The recall aid's line for a block whose page control is ``control`` ("" for any other control)."""
    return STEERING_LINES.get(str(control or ""), "")


def last_list(participation_id: int, approach_index: int, limit: int = THUMBNAILS_PER_BLOCK) -> List[dict]:
    """Title and image url of the first ``limit`` movies of the block's last shown list."""
    rec_set = None
    # a block finished early (2026-12-01): its final list is the one on screen at the finish, which the event names
    finished = (
        SaeSteeringEvent.query.filter_by(
            participation_id=participation_id, approach_index=int(approach_index), event_type="block-finished-early")
        .order_by(SaeSteeringEvent.id.desc()).first()
    )
    set_id = ((finished.raw_payload or {}).get("recommendation_set_id") if finished is not None else None)
    if set_id:
        rec_set = SaeRecommendationSet.query.filter_by(id=int(set_id), participation_id=participation_id).first()
    if rec_set is None:
        rec_set = (
            SaeRecommendationSet.query.filter_by(
                participation_id=participation_id, approach_index=int(approach_index)
            )
            .order_by(SaeRecommendationSet.iteration.desc(), SaeRecommendationSet.id.desc())
            .first()
        )
    if rec_set is None:
        return []
    items = (
        SaeRecommendationItem.query.filter_by(recommendation_set_id=rec_set.id)
        .order_by(SaeRecommendationItem.rank)
        .limit(limit)
        .all()
    )
    return [{"title": it.title, "url": (it.raw_payload or {}).get("url") or ""} for it in items]


_ARTICLE = re.compile(r"^(.+), (The|A|An|Les|La|Le|Il|El|Das|Der|Die)$")


def natural_title(title: str) -> str:
    """MovieLens keeps a leading article at the end ("Lion King, The (1994)"); shown in natural order ("The Lion King
    (1994)"). Display only (the same rule as the steering page and the elicitation)."""
    text = str(title or "")
    cut = text.find(" (")
    main, rest = (text[:cut], text[cut:]) if cut >= 0 else (text, "")
    m = _ARTICLE.match(main)
    if m:
        return "%s %s%s" % (m.group(2), m.group(1), rest)
    if main.endswith(", L'"):
        return "L'%s%s" % (main[: -len(", L'")], rest)
    return text


def render_recall_html(blocks: List[Dict]) -> str:
    """Markup for the recall aid. ``blocks``: dicts with name, goal, items (title, url) and, optionally, steered (the
    line saying how the block was steered)."""
    parts = ['<div class="recall-aid" id="recall-aid">']
    for block in blocks:
        goal = html.escape(block.get("goal") or "(no goal was stated)")
        steered = block.get("steered") or ""
        # the look is study.css section 13 (no inline styles): the name and how it was steered on one line, the goal,
        # then the last list's posters with their titles
        parts.append(
            '<div class="card mb-3 recall-block"><div class="card-body">'
            '<h5 class="card-title">%s</h5>%s'
            '<p class="recall-goal"><strong>Your goal:</strong> <em>%s</em></p>'
            '<div class="recall-thumbs">'
            % (html.escape(block.get("name") or ""),
               '<p class="recall-steered">%s</p>' % html.escape(steered) if steered else "", goal)
        )
        for item in block.get("items") or []:
            title = html.escape(natural_title(item.get("title") or ""))
            url = item.get("url") or ""
            img = (
                '<img src="%s" alt="%s" loading="lazy">' % (html.escape(url, quote=True), title)
                if url.startswith(("http://", "https://", "/"))
                else ""
            )
            parts.append('<div class="recall-thumb" title="%s">%s<div>%s</div></div>' % (title, img, title))
        if not block.get("items"):
            parts.append('<span class="text-muted small">(no list was shown)</span>')
        parts.append("</div></div></div>")
    parts.append("</div>")
    return "".join(parts)
