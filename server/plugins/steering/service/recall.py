"""Recall aid of the final page: each block's label and what the participant did and got in it.

The blocks are some minutes apart by the time the participant compares them. Two sources (study option
``selection_scope``): ``every_list`` (default since 2026-12-11) shows the movies the participant SELECTED in each block,
from the block's ``movie-feedback`` events with the round they were selected in (never the final recommendation list),
and the one study goal once; ``legacy`` shows a thumbnail of each block's last list (the list on screen at the finish
when the block ended early, 2026-12-01) and the block's goal. ``render_recall_html`` is pure (it escapes every value);
``last_list`` reads the last recommendation list per block and ``selected_movies`` the selections.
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


def selected_movies(participation_id: int, approach_index: int) -> List[dict]:
    """The movies the participant selected in the block, in the order of the lists and of the first click:
    ``[{"list_number", "title", "url"}]``. From the block's movie-feedback events (the latest state of each movie on
    each list: a later un-select takes it back); the title and poster come from the list the click was made on."""
    from . import selections

    out: List[dict] = []
    for number, rows in selections.selected_by_list(participation_id, approach_index).items():
        for row in rows:
            item = None
            if row.get("recommendation_set_id"):
                item = SaeRecommendationItem.query.filter_by(
                    recommendation_set_id=int(row["recommendation_set_id"]), movie_id=int(row["movie_id"])).first()
            out.append({
                "list_number": number,
                "title": item.title if item is not None else "Movie %d" % row["movie_id"],
                "url": ((item.raw_payload or {}).get("url") or "") if item is not None else "",
            })
    return out


def round_label(list_number: int, rounds_total: int) -> str:
    """"Round 1" .. "Round n" (the starting list is round 1) and "Final list" (the list after the last round)."""
    return "Final list" if int(list_number) > int(rounds_total) else "Round %d" % int(list_number)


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


NO_SELECTION = "You did not select a movie in this part."


def _thumb(title: str, url: str, tag: str = "") -> str:
    shown = html.escape(natural_title(title))
    img = (
        '<img src="%s" alt="%s" loading="lazy">' % (html.escape(url, quote=True), shown)
        if url.startswith(("http://", "https://", "/"))
        else ""
    )
    caption = ("%s: %s" % (html.escape(tag), shown)) if tag else shown
    return '<div class="recall-thumb" title="%s">%s<div>%s</div></div>' % (
        ("%s: %s" % (html.escape(tag), shown)) if tag else shown, img, caption)


def render_selected_recall_html(blocks: List[Dict], study_goal: str = "", rounds_total: int = 3) -> str:
    """Markup for the recall aid built from the movies the participant selected. ``blocks``: dicts with name,
    ``selected`` (``selected_movies``: list_number, title, url) and, optionally, steered (how the block was steered)
    and goal (the block's own goal, when goals are per block). ``study_goal``: the one goal, shown once above the
    blocks. A block without a selection says so."""
    parts = ['<div class="recall-aid" id="recall-aid">']
    if study_goal:
        parts.append('<div class="goal-reminder"><strong>Your goal:</strong> <em>%s</em></div>' % html.escape(study_goal))
    for block in blocks:
        steered = block.get("steered") or ""
        goal = block.get("goal") or ""
        parts.append(
            '<div class="card mb-3 recall-block"%s><div class="card-body">'
            '<h5 class="card-title">%s</h5>%s%s<div class="recall-thumbs">'
            % (_label_attr(block), html.escape(block.get("name") or ""),
               '<p class="recall-steered">%s</p>' % html.escape(steered) if steered else "",
               '<p class="recall-goal"><strong>Your goal:</strong> <em>%s</em></p>' % html.escape(goal) if goal else "")
        )
        for item in block.get("selected") or []:
            parts.append(_thumb(item.get("title") or "", item.get("url") or "",
                                round_label(item.get("list_number", 1), rounds_total)))
        if not block.get("selected"):
            parts.append('<span class="text-muted small">%s</span>' % html.escape(NO_SELECTION))
        parts.append("</div></div></div>")
    parts.append("</div>")
    return "".join(parts)


def _label_attr(block: Dict) -> str:
    """`` data-label="B"`` when the block carries its letter (``label``, the key of its answers below), else nothing."""
    label = str(block.get("label") or "").strip()
    return ' data-label="%s"' % html.escape(label) if label else ""


def render_recall_html(blocks: List[Dict], show_goal: bool = True) -> str:
    """Markup for the recall aid (``selection_scope`` legacy). ``blocks``: dicts with name, goal, items (title, url)
    and, optionally, steered (the line saying how the block was steered). ``show_goal`` False (a study without a
    goal): no goal line."""
    parts = ['<div class="recall-aid" id="recall-aid">']
    for block in blocks:
        goal = html.escape(block.get("goal") or "(no goal was stated)")
        goal_line = '<p class="recall-goal"><strong>Your goal:</strong> <em>%s</em></p>' % goal if show_goal else ""
        steered = block.get("steered") or ""
        # the look is study.css section 13 (no inline styles): the name and how it was steered on one line, the goal,
        # then the last list's posters with their titles
        parts.append(
            '<div class="card mb-3 recall-block"%s><div class="card-body">'
            '<h5 class="card-title">%s</h5>%s%s'
            '<div class="recall-thumbs">'
            % (_label_attr(block), html.escape(block.get("name") or ""),
               '<p class="recall-steered">%s</p>' % html.escape(steered) if steered else "", goal_line)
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
