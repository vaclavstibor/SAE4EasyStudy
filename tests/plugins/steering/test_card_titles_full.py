"""A movie card's title takes at most two lines under its poster (author, 2026-12-14: "limit the titles to two lines,
some movies take many"); a longer one ends in an ellipsis and is whole in a tooltip. This replaces the rule of 2026-12-12
(always whole). The caption of a recalled movie in the questionnaire is still never cut. The card shows no year
(author, 2026-12-14): the year is part of the description (the plot over the poster, the plot popover). The two marks
of the example-based interface show their whole phrase, "More like this" and "Less like this"."""
import pathlib
import re

CSS = (pathlib.Path(__file__).resolve().parents[3] / "server" / "static" / "study.css").read_text()


def _rules(selector):
    pat = re.compile(r"(^|\n)\s*([^{}\n]*" + re.escape(selector) + r"[^{}]*)\{([^}]*)\}")
    # the year inside the title is hidden on purpose (its own rule); a question about the title does not ask about it
    return [m.group(3) for m in pat.finditer(CSS) if ".sk-y" in selector or ".sk-y" not in m.group(2)]


def test_card_titles_take_at_most_two_lines():
    for sel in ("\n.movie-title {", "\n.rec-title {"):
        body = CSS[CSS.index(sel):].split("}", 1)[0]
        assert "display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2;" in body, sel
        assert "overflow: hidden" in body and "white-space: normal" in body, sel
        assert "nowrap" not in body and "max-height" not in body, sel     # two lines by the clamp, never by a fixed height
    # no other rule changes the number of lines (the narrow-window rule only makes the text smaller)
    assert CSS.count("-webkit-line-clamp: 2;") == 2
    for sel in (".rec-title", ".movie-title"):
        assert all("line-clamp" not in body or "-webkit-line-clamp: 2;" in body for body in _rules(sel)), sel


def test_a_shortened_title_is_whole_in_a_tooltip():
    root = pathlib.Path(__file__).resolve().parents[3]
    steer = (root / "server" / "plugins" / "steering" / "templates" / "steering_interface.html").read_text()
    assert '<div class="rec-title${titleParts.rest ? \' sk-cut\' : \'\'}" title="${shownTitle}">${titleParts.html}</div>' in steer
    page = (root / "server" / "platform" / "participant_flow" / "templates" / "preference_elicitation.html").read_text()
    assert '<div class="movie-hover-info" :title="item.displayName || item.displayTitle">' in page


def test_a_recalled_title_takes_at_most_three_lines_and_is_whole_in_a_tooltip():
    """The author, 2026-12-17: a title on the final comparison page takes three lines at most (before, it was never cut
    and a long one made its row of posters uneven). The whole caption is the tooltip of the poster."""
    bodies = _rules(".recall-thumb div")
    assert bodies
    for body in bodies:
        assert "-webkit-line-clamp: 3;" in body and "overflow: hidden" in body and "nowrap" not in body
    from server.plugins.steering.service import recall
    long_title = "Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1964)"
    thumb = recall._thumb(long_title, "", "Round 1")
    assert 'title="Round 1: %s"' % long_title in thumb and "<div>Round 1: %s</div>" % long_title in thumb


def test_the_two_marks_show_their_whole_phrase():
    """Author, 2026-12-14: the button keeps describing its effect, small, and nothing of it is cut. The two buttons stand
    one under the other, each as wide as the card."""
    root = pathlib.Path(__file__).resolve().parents[3]
    steer = (root / "server" / "plugins" / "steering" / "templates" / "steering_interface.html").read_text()
    assert '<span class="mk-w">${text}</span></button>' in steer and "mk-rest" not in steer
    assert "button(1, 'mark-more', 'More like this')}${button(-1, 'mark-less', 'Less like this')}" in steer
    assert "mk-rest" not in CSS                                            # no rule hides a part of the phrase
    assert ".rec-mark-bar { display: none; grid-template-columns: minmax(0, 1fr); gap: 3px; margin-top: 7px; }" in CSS
    button = CSS[CSS.index("\n.mark-btn {"):].split("}", 1)[0]
    # one line at the study's window sizes (checked in the browser); in a narrower card the phrase wraps, it is never cut
    assert "min-height: 24px; height: auto" in button and "font: 650 11px/1.15 var(--font)" in button
    assert "white-space: normal" in button and "nowrap" not in button
    assert "overflow" not in button and "ellipsis" not in button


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
