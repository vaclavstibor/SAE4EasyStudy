"""A movie's title is always shown whole under its poster (author, 2026-12-12): no ellipsis, no line clamp, no hidden
overflow on the title of a recommendation card, an elicitation card or a recalled movie. The card shows no year
(author, 2026-12-14): the year is part of the description (the plot over the poster, the plot popover)."""
import pathlib
import re

CSS = (pathlib.Path(__file__).resolve().parents[3] / "server" / "static" / "study.css").read_text()


def _rules(selector):
    pat = re.compile(r"(^|\n)\s*([^{}\n]*" + re.escape(selector) + r"[^{}]*)\{([^}]*)\}")
    # the year inside the title is hidden on purpose (its own rule); a question about the title does not ask about it
    return [m.group(3) for m in pat.finditer(CSS) if ".sk-y" in selector or ".sk-y" not in m.group(2)]


def test_titles_are_never_cut():
    for sel in (".rec-title", ".rec-title .sk-t", ".movie-title", ".recall-thumb div"):
        bodies = _rules(sel)
        assert bodies, sel
        for body in bodies:
            assert "ellipsis" not in body, sel
            assert "line-clamp" not in body, sel
            assert "nowrap" not in body, sel
            assert "overflow: hidden" not in body, sel


def test_the_part_after_a_colon_is_shown_and_the_year_is_not_drawn():
    assert re.search(r"\.rec-title \.sk-t, \.rec-title \.sk-tl \{ display: inline; \}", CSS)
    # the card's text keeps "(1994)" (the click log and a screen reader read it); nothing of it is drawn
    assert re.search(r"\.rec-title \.sk-y \{ position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset\(50%\);", CSS)
    assert ".rec-title .sk-y i" not in CSS and "display: none" not in _rules(".rec-title .sk-y")[0]


def test_cards_of_a_row_share_the_poster_text_and_control_tracks():
    """Author, 2026-12-13: identical cards within a row, the text area as high as the row's longest title, More / Less
    on one line; a long title makes the row higher (no fixed height that could cut it)."""
    card = re.search(r"\n\.rec-card \{([^}]*)\}", CSS).group(1)
    assert "grid-row: span 3" in card and "grid-template-rows: subgrid" in card
    assert "height:" not in card.replace("line-height:", "")
    assert ".rec-card > .rec-mark-bar { grid-row: 3; align-self: end; }" in CSS
    assert "@supports not (grid-template-rows: subgrid)" in CSS   # older browsers: equal cards, buttons at the bottom
    assert re.search(r"\.recommendations-scroll \{[^}]*grid-auto-rows: auto", CSS)
    for body in _rules(".rec-title"):
        assert "max-height" not in body and re.search(r"(^|[^-])height:", body) is None


def test_titles_wrap_between_words():
    for sel in ("\n.movie-title {", "\n.rec-title {"):
        body = CSS[CSS.index(sel):].split("}", 1)[0]
        assert "hyphens: manual" in body and "overflow-wrap: break-word" in body and "font-size: 12px" in body
    assert "hyphens: auto" not in CSS


def test_the_card_shows_no_year_and_the_description_carries_it():
    """Author, 2026-12-14: "remove the release year from the item cards; it can go to the plot / description". The
    title cell still fills the row's shared title track (cards of a row stay equal); it keeps no room for a year."""
    root = pathlib.Path(__file__).resolve().parents[3]
    assert ".rec-card > .rec-title { grid-row: 2; align-self: stretch; }" in CSS
    title = CSS[CSS.index("\n.rec-title {"):].split("}", 1)[0]
    assert "padding-bottom" not in title
    assert ".movie-year" not in CSS
    # elicitation: no year element on the card; the plot over the poster starts with it, "(1994) plot"
    page = (root / "server" / "platform" / "participant_flow" / "templates" / "preference_elicitation.html").read_text()
    assert "movie-year" not in page and ":data-year=\"item.displayYear || ''\"" in page
    assert '[data-year]:not([data-year=""])[data-overview]:not([data-overview=""])::after { content: "(" attr(data-year) ") " attr(data-overview); }' in CSS
    # steering page: the plot popover's title line is the natural title, which keeps the year ("The Lion King (1994)")
    steer = (root / "server" / "plugins" / "steering" / "templates" / "steering_interface.html").read_text()
    assert "pop.querySelector('.movie-popover-title').textContent = naturalTitle(card.dataset.title || '');" in steer
    assert re.search(r"\.movie-card \{\s*position: relative; display: flex; flex-direction: column;", CSS)
