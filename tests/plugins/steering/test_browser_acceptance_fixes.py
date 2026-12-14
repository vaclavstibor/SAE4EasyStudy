"""Defects found on rendered pages in the browser acceptance of 2026-12-13, each kept fixed by a rule of the one stylesheet.

The measurements themselves (equal cards, aligned buttons, no cut title, two rows of ten) are taken on the running
application by the participant walk of the thesis repository (scripts/write/fig_interfaces_walk.py)."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[3]
CSS = (ROOT / "server" / "static" / "study.css").read_text()


def _body(selector):
    return CSS[CSS.index(selector):].split("}", 1)[0]


def test_the_second_comparison_question_hides_the_approach_chosen_first():
    """The page's script hides that label inline, but the questionnaire's display rule is !important: the label stayed on
    screen as a dead button although the page says the second question shows only the other two approaches."""
    assert "html .q-wrap .choice-row label:has(input:disabled) { display: none !important; }" in CSS
    from server.plugins.steering.service import ranking
    assert "i.disabled=same" in ranking._BW_JS      # the rule above relies on the script disabling that input


def test_a_feature_name_in_the_read_only_bars_is_never_cut():
    """'Animated Family Comedies - e.g. Madagasca...' : the name of a feature and its example movie show whole."""
    label = _body("\n.text-bridge-label {")
    assert "ellipsis" not in label and "nowrap" not in label and "overflow: hidden" not in label
    row = _body("\n.text-bridge-row {")
    assert "min-height: 24px" in row and re.search(r"(^|[^-])height:", row.replace("min-height", "")) is None


def test_the_keyboard_ring_of_a_slider_is_on_its_thumb_only():
    """The page-wide focus outline (!important) drew a box across the slider's label."""
    assert ".slider-control:focus-visible { outline: none !important; }" in CSS


def test_recalled_movies_have_room_for_their_titles():
    assert re.search(r"\.recall-thumbs \{[^}]*repeat\(8, minmax\(0, 1fr\)\)", CSS)
    assert "anywhere" not in _body("\n.recall-thumb div {")


def test_the_elicitation_card_shows_the_title_without_a_year_and_one_short_way_on():
    page = (ROOT / "server" / "platform" / "participant_flow" / "templates" / "preference_elicitation.html").read_text()
    assert '<div class="movie-title">[[ item.displayName || item.displayTitle ]]</div>' in page
    assert "movie-year" not in page and ":data-year=\"item.displayYear || ''\"" in page   # the year is in the plot over the poster
    assert ':disabled="disableNextStep || selected.length < 5"' in page      # no dead click before five movies are selected
    import json
    en = json.loads((ROOT / "server" / "platform" / "participant_flow" / "static" / "languages" / "en" / "en.json").read_text())
    assert en["elicitation_finish"] == "Continue"


def test_a_slider_moved_in_the_search_results_stays_on_screen_when_the_results_close():
    """Before: after "Back to the 16 concepts" the moved concept was nowhere on the page until the next list."""
    page = (ROOT / "server" / "plugins" / "steering" / "templates" / "steering_interface.html").read_text()
    assert "function keepMovedResultsInSight()" in page
    closing = page[page.index("if (q.length < 2) {"):].split("return;", 1)[0]
    assert "showSearchView(false);" in closing and "keepMovedResultsInSight();" in closing
    body = page[page.index("function keepMovedResultsInSight()"):].split("\n        }\n", 1)[0]
    assert "sliderCardHtml(fid, featureLabelMap[fid], featureDescMap[fid], featureAdjustments[fid]" in body
    assert "wireFeatureControl(fid)" in body and "fitSliderRows()" in body


def test_an_elicitation_title_without_a_year_does_not_show_its_genres():
    """Seen on the rendered page, 2026-12-14: "Ready Player One Action|Sci-Fi|Thriller genre_action|..." as a card title.
    42 catalogue titles have no year; their title ends where the genre list of the search text starts."""
    js = (ROOT / "server" / "platform" / "participant_flow" / "static" / "preference_elicitation.js").read_text()
    assert 'const at = displayTitle.lastIndexOf(suffix);' in js and "if (!yearMatch && at > 0) {" in js
    assert "displayTitle.endsWith(suffix)" not in js
