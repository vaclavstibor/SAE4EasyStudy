"""A movie's title is always shown whole under its poster (author, 2026-12-12): no ellipsis, no line clamp, no hidden
overflow on the title of a recommendation card, an elicitation card or a recalled movie; the year is shown under it."""
import pathlib
import re

CSS = (pathlib.Path(__file__).resolve().parents[3] / "server" / "static" / "study.css").read_text()


def _rules(selector):
    pat = re.compile(r"(^|\n)\s*([^{}\n]*" + re.escape(selector) + r"[^{}]*)\{([^}]*)\}")
    return [m.group(3) for m in pat.finditer(CSS)]


def test_titles_are_never_cut():
    for sel in (".rec-title", ".rec-title .sk-t", ".movie-title", ".recall-thumb div"):
        bodies = _rules(sel)
        assert bodies, sel
        for body in bodies:
            assert "ellipsis" not in body, sel
            assert "line-clamp" not in body, sel
            assert "nowrap" not in body, sel
            assert "overflow: hidden" not in body, sel


def test_after_colon_part_and_year_are_shown():
    assert re.search(r"\.rec-title \.sk-t, \.rec-title \.sk-tl \{ display: inline; \}", CSS)
    assert re.search(r"\.rec-title \.sk-y \{ display: block;", CSS)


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


def test_titles_wrap_between_words_and_the_year_is_small_grey_text_without_parentheses():
    for sel in ("\n.movie-title {", "\n.rec-title {"):
        body = CSS[CSS.index(sel):].split("}", 1)[0]
        assert "hyphens: manual" in body and "overflow-wrap: break-word" in body and "font-size: 12px" in body
    assert "hyphens: auto" not in CSS
    assert re.search(r"\.movie-year \{[^}]*font-size: 11px[^}]*color: var\(--muted\)", CSS)
    # the recommendation card's text keeps "(1994)" for the click log; only the digits are drawn
    assert re.search(r"\.rec-title \.sk-y \{ display: block;[^}]*font-size: 0;[^}]*color: var\(--muted\)", CSS)
    assert ".rec-title .sk-y i { font-style: normal; font-size: 11px; }" in CSS


def test_the_years_of_a_row_stand_on_one_line():
    """Author, 2026-12-13: "release years aligned consistently". The title cell fills the row's shared title track and
    the year stands on its bottom line; the elicitation card puts the year on the bottom line of the card."""
    assert ".rec-card > .rec-title { grid-row: 2; align-self: stretch; }" in CSS
    title = CSS[CSS.index("\n.rec-title {"):].split("}", 1)[0]
    assert "position: relative" in title and "padding-bottom: 16px" in title
    assert re.search(r"\.rec-title \.sk-y \{ display: block; position: absolute;[^}]*bottom: 0;", CSS)
    assert re.search(r"\.movie-card \{\s*position: relative; display: flex; flex-direction: column;", CSS)
    assert re.search(r"\.movie-hover-info \{[^}]*flex: 1 0 auto; display: flex; flex-direction: column;", CSS)
    assert re.search(r"\.movie-year \{[^}]*margin-top: auto;", CSS)
