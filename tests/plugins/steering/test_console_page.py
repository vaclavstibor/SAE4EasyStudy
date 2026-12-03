"""The console page (2026-12-02): the steering page as one window with three zones (the author picked the "console"
mock-up). Torch-free: the pure functions are cut out of the template and run in node; the rest checks the rendered markup and
the stylesheet.  Package B1a: skeleton, tokens for both skins, the layout solver, the card, the coach, the main button."""

import json
import re
from pathlib import Path

import pytest

from tests.plugins.steering.test_interface_js_logic import SRC, _function_source, _node, needs_node
from tests.plugins.steering.test_study_features import _markup, _render

ROOT = Path(__file__).resolve().parents[3]
CSS = (ROOT / "server/static/study.css").read_text(encoding="utf-8")
SECTION11 = CSS[CSS.index("/* ---- 11 steering page"): CSS.index("/* ---- 12 questionnaires")]


# ---- the layout solver ---------------------------------------------------------------------------------------------

@needs_node
def test_the_solver_gives_the_planned_boxes_at_the_five_study_windows():
    """steerLayout(W, H): poster box (pw x ph) and console height at the windows of the study, with the strip above the
    list at every height (22 px below 800, 24 above; BUILD_PLAN D3)."""
    got = _node(_function_source("steerLayout") + """
        const rows = [[1920, 950], [1536, 730], [1440, 900], [1366, 650], [1280, 600]].map(w => {
            const r = steerLayout(w[0], w[1]); return [r.pw, r.ph, r.con, r.st, r.bar, r.side, r.gap];
        });
        console.log(JSON.stringify(rows));""")
    assert got == [
        [178, 267, 226, 24, 48, 24, 10],
        [140, 197, 186, 22, 42, 16, 8],
        [133, 200, 226, 24, 48, 16, 8],
        [115, 161, 186, 22, 36, 16, 6],
        [102, 143, 172, 22, 36, 16, 6],
    ]


@needs_node
def test_a_longer_strip_takes_its_height_from_the_posters_not_the_console():
    got = _node(_function_source("steerLayout") + """
        const out = [[1366, 650], [1280, 600], [1920, 950]].map(w => {
            const one = steerLayout(w[0], w[1], {stripLines: 1}), two = steerLayout(w[0], w[1], {stripLines: 2});
            return [two.st - one.st, one.con === two.con, one.ph - two.ph];
        });
        console.log(JSON.stringify(out));""")
    for extra, same_console, lost in got:
        assert extra == 18 and same_console and 7 <= lost <= 10


@needs_node
def test_the_solver_never_throws_and_never_returns_a_negative_size():
    got = _node(_function_source("steerLayout") + """
        const bad = [];
        for (const [w, h] of [[1100, 560], [1000, 500], [800, 400], [2560, 1440], [3440, 1000], [1920, 1200], [1600, 1000], [1164, 545], [1242, 591], [1491, 709]]) {
            const r = steerLayout(w, h, {stripLines: 2});
            for (const k of ['side', 'gap', 'bar', 'rg', 'ph', 'pw', 'con', 'lpad', 'foot', 'fg', 'st'])
                if (!(r[k] >= 0) || Number.isNaN(r[k])) bad.push([w, h, k]);
            if (r.pw < 40 || r.ph < 60) bad.push([w, h, 'clamp']);
        }
        console.log(JSON.stringify(bad));""")
    assert got == []


def test_the_solver_runs_before_the_first_paint_and_only_on_the_listed_events():
    head = SRC.split("<script src=", 1)[0]
    assert "function steerLayout(" in head and "applyLayout();" in head   # in the page's first script, right after <body>
    assert SRC.index("function applyLayout(") < SRC.index('<a class="sk-skip-link"')
    for event in ("'resize'", "'orientationchange'"):
        assert "addEventListener(%s, scheduleLayout)" % event in SRC
    assert "visualViewport" in SRC and "document.fonts.ready.then(scheduleLayout)" in SRC
    assert "requestAnimationFrame(" in _function_source("scheduleLayout")
    # nothing else calls the solver (never at the end of a render)
    assert len(re.findall(r"\bapplyLayout\(\)", SRC)) == 4   # first paint, scheduleLayout, fitStrip, the definition's own call
    assert not re.search(r"\blayoutGrid\b|\bgridColumns\b|\bclampPlots\b|ResizeObserver", SRC)


# ---- the card ------------------------------------------------------------------------------------------------------

@needs_node
def test_the_card_title_parts_add_up_to_the_title_byte_for_byte():
    """The log's label of a card is its text: splitting the title into spans for the stylesheet must not change it."""
    titles = ["The Matrix (1999)", "Star Trek: First Contact (1996)", "No Year At All", "Seven (a.k.a. Se7en) (1995)", "X" * 120 + " (2000)",
              "Double  Space:  Colon (2005)", "Title (1999) extra", "A: b (1999)", "", "(2001)", "Tom & Jerry: The Movie (1992)", "Title\\t(1999)"]
    got = _node("const escapeText = v => String(v).replace(/[&<>\"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;', \"'\": '&#39;'}[c]));"
                + _function_source("splitCardTitle")
                + "const titles = %s; console.log(JSON.stringify(titles.map(t => { const p = splitCardTitle(t);"
                  " return [p.name + p.rest + p.gap + (p.year ? '(' + p.year + ')' : '') === t, p.rest !== '', p.year]; })));" % json.dumps(titles))
    assert [ok for ok, _, _ in got] == [True] * len(titles)
    cut = {t: c for t, (_, c, _) in zip(titles, got)}
    assert cut["Star Trek: First Contact (1996)"] is True   # long, colon after 8 characters: the short title shows
    assert cut["The Matrix (1999)"] is False and cut["A: b (1999)"] is False
    assert [y for _, _, y in got][:2] == ["1999", "1996"]


def test_the_card_keeps_its_markup_and_puts_the_marks_in_the_foot():
    cards = _function_source("renderRecommendations")
    assert 'role="button"' in cards and 'onclick="toggleLikeFromCard(this)"' in cards   # kept: removing them would change the click log
    assert "${CONFIG.exampleMode ? markBarHtml(movieId) : ''}" in cards
    assert "aria-pressed" in cards and "startingList || isStudyLocked" in cards          # only where the card can be toggled
    assert ".rec-card::after {" in SECTION11 and 'content: "Select"' in SECTION11 and 'content: "Plot"' in SECTION11
    assert "attr(data-overview)" not in SECTION11


def test_the_unscoped_card_rules_of_the_shared_stylesheet_are_gone():
    """Section 8 is shared with the elicitation page: the .rec-* halves are removed, the movie-card halves stay."""
    section8 = CSS[CSS.index("/* ---- 8 the movie card"): CSS.index("/* ---- 9 elicitation")]
    assert ".rec-" not in section8 and ".movie-poster-frame {" in section8 and ".selected-badge {" in section8
    steering_only = re.compile(r"^[.#](feature-search|search-|sliders-grid|slider-|toggle-|text-|detected-tags|bars-heading|example-|activity-|history-|suggestion-chip|parse-text-btn)")
    for line in SECTION11.splitlines():
        if not line.strip() or line[0].isspace() or line.startswith(("body.steer-page", "/*", "@", "}", " *")):
            continue
        assert steering_only.match(line), "an unscoped rule in the steering section: %s" % line[:80]


# ---- the coach (the steps of the round) ---------------------------------------------------------------------------------

COACH = """
    const base = {starting: false, selecting: false, final: false, complete: false, finishAsk: false, pending: 0, round: 2, maxRound: 3,
                  selected: 2, steer: 'THE-SENTENCE', criterion: 'CRIT', copy: 'COPY', questionnaire: true};
    const state = o => Object.assign({}, base, o);
    const brief = s => coachSteps(s).map(x => x.state[0] + ':' + x.label + (x.guide ? '|' + x.guide : '') + (x.sub ? '|' + x.sub : '') + (x.small ? '|' + x.small : ''));
"""


@needs_node
def test_the_coach_table_covers_every_state_of_the_matrix():
    got = _node(_function_source("coachSteps") + COACH + """
        console.log(JSON.stringify({
            r1: brief(state({starting: true, round: 1, selected: 0})),
            r1wait: brief(state({starting: true, round: 1, pending: 2})),
            locked: brief(state({selecting: true})),
            confirmed: brief(state({})),
            confirmedWait: brief(state({pending: 1})),
            confirmedWaitR3: brief(state({pending: 1, round: 3})),
            finish: brief(state({finishAsk: true})),
            r3idle: brief(state({round: 3})),
            final: brief(state({final: true, round: 4})),
            complete: brief(state({complete: true, round: 4})),
            completeNoQ: brief(state({complete: true, questionnaire: false})),
        }));""")
    assert got["r1"] == ["c:Steer the list|Steer the list|THE-SENTENCE", "t:Get your new list", "l:Pick movies you would watch"]
    assert got["r1wait"][0] == "d:Steer the list" and got["r1wait"][1].startswith("c:Get your new list|Get your new list.")
    assert got["locked"] == ["c:Pick movies you would watch|CRIT|COPY", "l:Steer the list", "l:Get the next list"]
    assert got["confirmed"] == ["d:Selection confirmed|2 movies selected", "c:Steer the list|Steer the list|THE-SENTENCE", "t:Get the next list"]
    assert got["confirmedWait"][2].startswith("c:Get the next list|Get your next list.")
    assert got["confirmedWaitR3"][2].startswith("c:Get the final list|Get your final list.")
    assert got["finish"][2].startswith("c:Finish or keep going|Finish here, or keep going?")
    assert got["r3idle"][2] == "t:Get the final list"
    assert got["final"] == ["c:Pick movies you would watch|CRIT|COPY", "l:Questionnaire"]
    assert got["complete"][0] == "d:Pick movies you would watch" and got["complete"][1].startswith("c:Questionnaire|You finished this approach.|A short questionnaire follows.")
    assert got["completeNoQ"][1] == "c:Next|You finished this approach."


@needs_node
def test_the_steps_use_the_same_words_in_every_condition():
    """Only the condition's own instruction sentence (``steer``) differs; every other word of every state is the same."""
    got = _node(_function_source("coachSteps") + COACH + """
        const states = [state({starting: true, round: 1}), state({starting: true, round: 1, pending: 1}), state({selecting: true}), state({}),
                        state({pending: 2}), state({finishAsk: true}), state({round: 3}), state({final: true}), state({complete: true})];
        const a = states.map(s => JSON.stringify(coachSteps(Object.assign({}, s, {steer: 'S sentence'}))));
        const b = states.map(s => JSON.stringify(coachSteps(Object.assign({}, s, {steer: 'T sentence'}))));
        console.log(JSON.stringify(a.map((x, i) => x.replace(/S sentence/g, 'X') === b[i].replace(/T sentence/g, 'X'))));""")
    assert all(got)


def test_the_coach_is_display_only_and_announces_only_a_changed_step():
    coach = _function_source("renderCoach")
    assert "<button" not in coach and "<a " not in coach and "<input" not in coach and "tabindex" not in coach and "onclick" not in coach
    assert "coachCurrent !== null && key !== coachCurrent" in coach     # the live region speaks when the current step changes
    assert 'id="coach-steps"' in SRC and 'id="sk-coach-live" role="status" aria-live="polite"' in SRC
    assert "signature === coachSignature" in coach                      # not re-rendered on every keystroke
    # the guide in the steering state is the condition's own pinned sentence (read from the paragraph), not a coach text of its own
    assert ".steering-instructions" in _function_source("coachState")


# ---- the skin ------------------------------------------------------------------------------------------------------

def test_the_skin_is_a_study_setting_light_by_default_and_never_a_control():
    for value, want in ((None, "light"), ("light", "light"), ("dark", "dark")):
        extra = {} if value is None else {"steering_theme": value}
        page = _render("sliders", ["sliders", "reset"], **extra)
        assert '<body class="steer-page" data-skin="%s">' % want in page, value
    junk = _render("sliders", ["sliders", "reset"], steering_theme="neon")
    assert 'data-skin="neon"' in junk       # the template prints what the context gives ...
    from server.plugins.steering.service import session_controller as sc
    assert '"dark" if conf.get("steering_theme") == "dark" else "light"' in Path(sc.__file__).read_text(encoding="utf-8")   # ... which is light or dark
    page = _markup(_render("sliders", ["sliders", "reset"], steering_theme="dark"))
    for word in ("Light", "Colour", "skin", "theme"):                      # no control: nothing on the page offers a look
        assert word not in re.sub(r'data-skin="dark"', "", page), word
    assert "prefers-color-scheme" not in CSS and "localStorage" not in SRC


def test_the_two_skins_define_the_same_tokens_and_only_colours_and_shadows_differ():
    light = re.search(r"/\* 11a tokens: LIGHT.*?\*/\s*body\.steer-page \{(.*?)\n\}", SECTION11, re.S).group(1)
    dark = re.search(r"/\* 11a tokens: DARK.*?\*/\s*body\.steer-page\[data-skin=\"dark\"\] \{(.*?)\n\}", SECTION11, re.S).group(1)
    names = lambda block: set(re.findall(r"(--sk-[a-z0-9-]+):", block))
    assert names(light) >= names(dark)
    assert names(light) - names(dark) <= {"--sk-pill-selfw"}          # the light-only weight of the selected pill (its dark value is inherited)
    # no size, font, radius or layout name in a skin block: the skins change colours and shadows only
    for name in names(light):
        assert not re.match(r"--sk-(f-[a-z]+|r-[a-z]|cA|cC|zpad|zv|btn|scols|srows|ph|pw|con|bar|gap|side|st|H)$", name), name


# ---- the wording that changed, pinned (BUILD_PLAN A0.15) ---------------------------------------------------------------

def test_the_new_pinned_strings():
    page = _markup(_render("sliders", ["sliders", "reset"], block_goal="G"))
    assert "These movies are based only on the movies you picked." in page
    assert "Steer them with the controls below, then click Get Recommendations." in page
    assert "Skip to the steering control" in page and 'id="skip-to-steering" href="#steering-panel"' in page
    assert 'id="steering-panel" tabindex="-1"' in page
    final = _markup(_render("sliders", ["sliders", "reset"], iteration=4, iteration_locked_final=True))
    assert "Click a poster to select it, then confirm with the button on the right." in final
    assert "Select movies you would consider watching in the near future" in _function_source("coachState")
    assert "Click a poster to select it, click it again to undo. Then confirm with the button on the right." in _function_source("coachState")


def test_the_console_has_the_three_zones_in_the_order_the_tab_key_follows():
    page = _markup(_render("sliders", ["sliders", "reset"], block_goal="G"))
    order = [page.index(x) for x in ('id="zone-coach"', 'id="steering-panel"', 'id="control-footer"')]
    assert order == sorted(order)
    footer = page[page.index('id="control-footer"'):]
    inner = [footer.index(x) for x in ('id="control-state"', 'id="approval-group"', 'id="action-buttons"', 'id="finish-confirm"', 'id="control-bar"')]
    assert inner == sorted(inner)                       # the order on the screen is the order of the DOM
    assert '<aside class="control-column console' in page and page.index("</aside>") > page.index('id="control-bar"')
    assert page.count('id="approve-preferences-btn"') == 1 and page.index('id="approve-preferences-btn"') > page.index('id="approval-group"')
    assert 'id="recs-single"' in page                   # the id the server reads as the list id
    assert re.search(r'class="control-state" id="control-state" role="status"', page)


def test_the_round_marks_show_the_current_round_and_all_four_on_the_final_list():
    r2 = _markup(_render("sliders", ["sliders", "reset"], iteration=2))
    assert re.search(r'<span class="round-marks"[^>]*><i class="on"></i><i class="on cur"></i><i></i><i></i></span>', r2)
    final = _markup(_render("sliders", ["sliders", "reset"], iteration=4, iteration_locked_final=True))
    assert re.search(r'<i class="on"></i><i class="on"></i><i class="on"></i><i class="on cur"></i>', final)
    early = _markup(_render("sliders", ["sliders", "reset"], iteration=2, finished_early=True))
    assert re.search(r'<i class="on"></i><i class="on"></i><i class="on"></i><i class="on cur"></i>', early)   # a block finished early: 4 of 4 on reload too


def test_the_buttons_keep_their_words_and_the_names_the_server_reads():
    page = _markup(_render("sliders", ["sliders", "reset"]))
    for word in (">Get Recommendations</button>", ">Finish with this list</button>", ">Undo last change</button>", ">Reset all controls</button>",
                 ">Yes, finish</button>", ">Keep going</button>", ">I'm done with the selection</button>"):
        assert word in page, word
    assert "Finish this part with this list? It becomes your final list and you get no new recommendations. Changes you have not sent are dropped." in re.sub(
        r"<[^>]+>", "", page)
    for name in ("sliders", "Sliders"):
        assert "Approach A" in page and ">%s<" % name not in page   # no condition's name next to the block label


def test_the_look_is_normalised_into_the_config_snapshot_of_the_export():
    from server.plugins.steering.study_config import normalize_study_config

    assert normalize_study_config({})["steering_theme"] == "light"
    assert normalize_study_config({"steering_theme": "dark"})["steering_theme"] == "dark"
    assert normalize_study_config({"steering_theme": "neon"})["steering_theme"] == "light"
    assert normalize_study_config({"steering_theme": None})["steering_theme"] == "light"


# ---- package B1b: the locked view, the finished part, the finish question, loading and toasts ------------------------------

IN_FORCE = """const escapeText = v => String(v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
    const IN_FORCE_MAX = 4; const IN_FORCE_RELOAD = 'Your earlier steering is already in this list.';"""


@needs_node
def test_the_locked_view_model_shows_at_most_four_items_in_every_condition():
    got = _node(IN_FORCE + _function_source("inForceModel") + """
        const moved = [0.1, -0.9, 0.5, 0.35, -0.2, 0.05, 0.6].map((v, i) => ({label: 'c' + i, value: v}));
        const chips = [1, 2, 3, 4, 5, 6].map(i => ({sign: i % 2 ? 1 : -1, text: 'r' + i, count: 1}));
        const a = inForceModel({kind: 'S', moved}), b = inForceModel({kind: 'T', chips}), c = inForceModel({kind: 'C', more: 2, less: 1});
        console.log(JSON.stringify({
            s: [a.items.map(x => x.label), a.extra, a.note], t: [b.items.length, b.extra, b.empty], c: [c.items, c.note],
            s0: inForceModel({kind: 'S', moved: []}), s0r: inForceModel({kind: 'S', moved: [], reloaded: true}),
            sr: inForceModel({kind: 'S', moved: [moved[0]], reloaded: true}).note, t0: inForceModel({kind: 'T', chips: []}).empty,
            c0: inForceModel({kind: 'C', more: 0, less: 0}).note, c0r: inForceModel({kind: 'C', more: 0, less: 0, reloaded: true}).note,
            labels: [a.label, b.label, c.label]}));""")
    assert got["s"] == [["c1", "c6", "c2", "c3"], 3, "All other concepts are at 0.00."]       # the strongest first, the rest as "+3 more"
    assert got["t"] == [4, 2, ""] and got["c"][0] == [{"sign": 1, "n": 2}, {"sign": -1, "n": 1}]
    assert got["c"][1] == "Marks from earlier rounds act now."
    assert got["s0"]["empty"] == "No concept moved." and got["t0"] == "No request." and got["c0"] == "No marks yet."
    # after a reload the page cannot know what acts: the neutral line, never "No concept moved." / "No marks yet."
    assert got["s0r"]["empty"] == got["sr"] == got["c0r"] == "Your earlier steering is already in this list."
    assert got["labels"] == ["Concepts you moved (they act now)", "Your requests in force", "Your marks in force"]


@needs_node
def test_the_locked_view_bars_show_three_rows_escape_the_labels_and_hold_no_control():
    got = _node(IN_FORCE + _function_source("inForceBarsHtml") + """
        const atoms = [{label: 'a', coef: 0.2}, {label: '<script>x</script>', coef: -1}, {label: 'c', coef: 0.5}, {label: 'd', coef: 0.4}];
        console.log(JSON.stringify([inForceBarsHtml(atoms), inForceBarsHtml([]), inForceBarsHtml(null), inForceBarsHtml([{label: 'z', coef: 'x'}])]));""")
    html = got[0]
    assert html.count('class="sk-if-brow') == 3 and "<script>" not in html and "&lt;script&gt;" in html
    assert got[1] == got[2] == got[3] == ""
    assert not re.search(r"<(button|a|input|select|textarea)\b|\sid=|tabindex|role=|data-log", html)


def test_the_locked_view_is_display_only_and_not_a_control():
    """What the log records is controls: the view and the lines of the finished part carry none of the logged selectors."""
    code = _function_source("renderInForce") + _function_source("inForceBarsHtml") + _function_source("renderLockedSelection")
    assert not re.search(r"<(button|a|input|select|textarea|summary)\b|\sid=|tabindex|role=|slider-card|movie-card|data-log-control", code)
    page = _markup(_render("sliders", ["sliders", "reset"], iteration=2, block_goal="G"))
    target = page[page.index('id="steering-lock-target"'):]
    assert target.index('id="in-force"') < target.index('class="sliders-section"')      # first in the target, before the live control
    assert page.count('id="in-force"') == 1
    assert re.search(r'<div class="sk-in-force" id="in-force" aria-label="[^"]+"></div>', page)
    # it is written when the console's state changes, and only while the panel is locked
    assert "renderInForce();" in _function_source("refreshConsoleView") and "if (!box || !steeringIsLocked()) return;" in _function_source("renderInForce")


def test_the_lock_panel_keeps_the_apps_line_and_the_way_out():
    page = _markup(_render("sliders", ["sliders", "reset"], iteration=2, block_goal="G"))
    hint = page[page.index('id="lock-hint"'):]
    hint = hint[:hint.index("</div>")]
    assert "Confirm your selection to steer the next list" in hint and "Press “I'm done” on the right" in hint
    assert 'aria-hidden="true"' in hint                                    # the icon and the arrow are drawings
    css = SECTION11
    # the live control is not shown while locked; the lock panel sits right of what acts; the state line is for screen readers only
    assert "steering-panel.locked .steering-lock-target > :not(.sk-in-force) { display: none !important; }" in css
    assert re.search(r"\.steering-panel\.awaiting-selection \.lock-hint \{\s*grid-column: 2;", css)
    assert re.search(r"\.console\.sk-selecting \.control-state \{ position: absolute; width: 1px;", css)
    assert "opacity: .5" not in css[css.index("/* 11f the console"):css.index("/* zone A: the steps")]


def test_the_finished_part_has_its_line_and_the_buttons_keep_the_columns_of_zone_c():
    page = _markup(_render("sliders", ["sliders", "reset"], iteration=4, iteration_locked_final=True))
    assert page.count('class="sk-lock-sel"') == page.count("lock-msg-btn") == 2      # one per way on (the sequential page has two; the other variant has one)
    assert _markup(_render("sliders", ["sliders", "reset"], iteration=4, iteration_locked_final=True, is_sequential=False)).count('class="sk-lock-sel"') == 1
    code = _function_source("renderLockedSelection")
    assert "Selection confirmed \u00b7 ${n}" in code and "'movie' : 'movies'" in code
    # the way on stands exactly where zone C's buttons stand: its column is zone C minus the right gutter and the zone's padding
    assert "calc(var(--sk-cC) - var(--sk-side) - var(--sk-zpad))" in SECTION11
    assert re.search(r"\.console \.steering-lock-message \.lock-msg-btn \{[^}]*font-size: var\(--sk-f-b\)", SECTION11)   # wins over .btn.big


def test_the_finish_question_keeps_its_text_and_drops_what_it_says_it_drops():
    """The question says: changes you have not sent are dropped. The three conditions' waiting changes are dropped in the
    page (marks, the text box, slider values back to what was sent) and the server discards the draft request."""
    body = _function_source("finishBlockEarly")
    assert "delete exampleMarks[movieId]" in body                                   # C: marks
    assert "box.value = ''" in body                                                  # T: the box
    assert "featureAdjustments[fid] = sentAdjustments[fid] || 0" in body             # S: slider values back to what was sent
    actions = (ROOT / "server/plugins/steering/routes/steering/actions.py").read_text(encoding="utf-8")
    assert 'text_requests.save(draft_state={"text": "", "clauses": []})' in actions   # T: the draft request of the round
    show = _function_source("showFinishConfirm") + _function_source("hideFinishConfirm")
    assert "getElementById('finish-no-btn')?.focus()" in show and "moveFocus('#finish-early-btn')" in show
    assert "event.key === 'Escape') hideFinishConfirm()" in SRC


@needs_node
def test_an_error_toast_is_not_one_of_the_two_that_the_stylesheet_may_hide():
    got = _node("""const el = {}; const container = {appendChild() {}};
        const document = {getElementById: () => container, createElement: () => el};
        const setTimeout = () => 0;""" + _function_source("showToast") + """
        const out = {};
        for (const m of ['Error: x', 'Error getting recommendations: y', 'Could not finish this part. Please try again.', 'Could not record the mark. Please try again.',
                         'Your last change was undone.', 'Concept set back to 0.']) { showToast(m); out[m] = el.className; }
        console.log(JSON.stringify(out));""")
    assert [c for c in got.values()].count("toast-msg sk-toast-error") == 4 and got["Your last change was undone."] == "toast-msg"
    assert ".toast-msg:nth-last-child(n+3):not(.sk-toast-error) { display: none; }" in SECTION11
    assert "@keyframes toast-in" in SECTION11 and "@keyframes toast-out" in SECTION11


def test_a_running_request_is_marked_busy_and_the_console_takes_no_clicks():
    assert "body.steer-page.is-busy .console { pointer-events: none; }" in SECTION11
    assert "setAttribute('aria-busy'" in SRC and "attributeFilter: ['class']" in SRC
    assert "document.body.classList.add('is-busy')" in _function_source("runBusy")      # runBusy itself is unchanged
    assert 'role="status"' in SRC[SRC.index('id="loading-overlay"'):SRC.index('id="loading-overlay"') + 400]


# ---- package B2a: condition S (the 16 concepts) --------------------------------------------------------------------------

@needs_node
def test_the_slider_hint_says_only_what_is_true_and_never_the_app_instruction_again():
    got = _node(_function_source("sliderHintText") + """
        const t = [{}, {movedFirst: true}, {pending: true}, {scrolls: true}, {scrolls: true, movedFirst: true, pending: true}].map(sliderHintText);
        console.log(JSON.stringify(t));""")
    assert got == ["", "Applied concepts come first", "dashed: waits for Get Recommendations",
                   "Scroll for the rest", "Scroll for the rest · dashed: waits for Get Recommendations"]
    assert "right is more" not in _function_source("sliderHintText")       # the pinned S instruction already says it


def test_the_tiles_keep_the_apps_markup_and_text_and_the_search_gets_one_new_control():
    page = _markup(_render("sliders", ["sliders", "reset"], block_goal="G"))
    assert re.search(r'<button type="button" id="feature-search-back" hidden>Back to the 16 concepts</button>', page)
    assert 'id="feature-search-btn" class="btn small">Search</button>' in page and 'placeholder="Search concepts, e.g. war"' in page
    assert 'id="sk-shint"' in page and page.count('id="feature-search-back"') == 1
    # the way back is an empty search: no query is added to the search history, no event of its own
    code = SRC[SRC.index("getElementById('feature-search-back')?.addEventListener"):][:400]
    assert "input.value = ''" in code and "executeSearch();" in code and "searchQueryHistory" not in code
    # the grid, the card and the control are the app's own elements
    for name in ('id="sliders-container"', 'class="slider-label"', 'class="slider-description-snippet"', 'class="slider-control"', 'class="slider-value"',
                 'class="slider-local-impact"', 'id="feature-search-results"'):
        assert name in page


def test_a_tile_that_waits_is_marked_by_the_same_rule_as_the_count_of_changes():
    code = _function_source("markPendingTiles")
    assert "featureAdjustments[fid] || 0) - (sentAdjustments[fid] || 0)) > 0.001" in code
    assert "Math.abs((featureAdjustments[k] || 0) - (sentAdjustments[k] || 0)) > 0.001" in _function_source("pendingChangeCount")
    assert "renderSliderHint();" in _function_source("renderControlState")


def test_the_tiles_are_laid_out_as_in_the_mock_up_and_the_impact_text_stays_for_screen_readers():
    for rule in ("grid-template-columns: repeat(var(--sk-scols), minmax(0, 1fr)); grid-template-rows: repeat(var(--sk-srows), minmax(45px, 1fr));",
                 "body.steer-page .slider-description-snippet { display: none; }",
                 "-webkit-line-clamp: 2",
                 "body.steer-page .slider-card.sk-pending {",
                 "body.steer-page .sliders-grid.sk-scrolls {"):
        assert rule in SECTION11, rule
    impact = SECTION11[SECTION11.index("body.steer-page .slider-local-impact {"):][:250]
    assert "clip: rect(0, 0, 0, 0)" in impact and "display: none" not in impact     # still announced ("more" / "less")
    assert "scrollHeight" not in _function_source("gridOverflow")                    # a hanging focus description is not an overflow


# ---- package B2b: conditions T and C --------------------------------------------------------------------------------------

def _t_page(**extra):
    return _markup(_render("text", ["text", "reset"], text_bridge_mode=True, text_examples=False, block_goal="G", **extra))


def _c_page(**extra):
    return _markup(_render("examples", ["examples", "reset"], block_goal="G", **extra))


def test_the_text_control_keeps_its_ids_and_words_and_has_no_example_request_anywhere():
    page = _t_page()
    for name in ('id="text-input"', 'id="text-input-counter"', 'id="parse-text-btn"', 'id="text-reading"', 'id="text-steering-no-match"',
                 'id="detected-tags-container"', 'id="text-requests"', 'id="text-requests-list"', 'id="text-steering-example"'):
        assert page.count(name) == 1, name
    assert ">Apply Text Preferences</button>" in page and "Press Enter to apply." in page
    assert "Not sure what to write? Start from your goal, or say what you want more or less of." in page
    assert 'placeholder="Type what you want more or less of"' in page
    # the study page shows no example request: not in the hint, not in the placeholder, not in a title
    for banned in ("Examples:", "less violence", "epic historical war", "make it scarier", "Try:"):
        assert banned not in page, banned
    # the line that says nothing was found is the page's own, without an example; the server's message is not shown
    assert "Nothing found for “${query}”, so nothing changed." in SRC and "noMatchBox.textContent = data.message" not in SRC
    assert "scrollIntoView" not in SRC[SRC.index("noMatchBox.textContent"):][:400]
    # reading line and no-match line come BEFORE the hint, so the stylesheet can swap them in with a sibling selector
    order = [page.index(x) for x in ('id="text-reading"', 'id="text-steering-no-match"', 'class="text-steering-hint"', 'id="parse-text-btn"')]
    assert order == sorted(order)
    assert ".text-reading.show ~ .text-steering-hint" in SECTION11 and '#text-steering-no-match:not([style*="display: none"])' in SECTION11


def test_the_chips_are_not_controls_apart_from_their_x_and_the_fold_buttons_sit_beside_the_list():
    state = {"active": [], "acting": [{"sign": 1, "query": "space", "phrase": "space", "count": 1, "key": "space", "new": True}],
             "draft_text": "", "shown": []}
    page = _t_page(text_requests_state=state)
    assert 'data-sign="1"' in page and "text-request-chip is-new" in page and 'data-remove-key="space"' in page
    assert re.search(r'id="sk-req-legend"[^>]*>dashed: waits for Get Recommendations</span>', page)
    assert "Your requests in this part</span>" in page                      # a heading in capitals by CSS: no colon in the text
    fold = _function_source("fitRequestChips")
    assert "wrap.insertBefore(btn, list)" in fold and "btn.id = 'req-unfold'" in fold and "btn.id = 'req-fold'" in fold
    assert "innerHTML" not in fold                                          # the list is never rewritten by the fit
    assert "|| fitting) return" in fold                                    # guard against re-entry (A0.10)
    assert "'earlier'" not in fold and "`+${hidden} earlier`" in fold
    # the delegated handler of the x ignores the two buttons for the remove path and opens or closes the fold
    handler = SRC[SRC.index("document.getElementById('text-requests')?.addEventListener('click'"):][:1400]
    assert "event.target.id === 'req-fold'" in handler and "event.target.id === 'req-unfold'" in handler
    assert handler.index("req-fold") > handler.index("removeKey")           # the remove path is first and unchanged
    assert "foldOpen = true; fitRequestChips(); moveFocus('#req-unfold')" in handler
    # chips that wait for Get Recommendations fold last
    assert "classList.contains('is-new') ? 1 : 0" in fold


@needs_node
def test_the_fold_keeps_the_chips_that_wait_and_the_names_of_the_hidden_ones_in_the_title():
    """fitRequestChips in a tiny fake DOM: three rows are too many for two, the oldest applied ones fold, the new ones stay."""
    got = _node(_function_source("fitRequestChips") + """
        let foldOpen = false, fitting = false;
        const mk = (text, isNew, top) => ({ style: { display: '' }, offsetTop: top, firstChild: { textContent: text },
            classList: { contains: c => c === 'is-new' && isNew } });
        const chips = [mk('more: a', false, 0), mk('less: b', false, 0), mk('more: c', false, 32), mk('less: d', true, 64), mk('more: e', true, 64)];
        const added = [];
        const wrap = { querySelectorAll: () => [], classList: { add() {}, remove() {} }, style: { setProperty() {}, removeProperty() {} },
            insertBefore: node => added.push(node), querySelector: () => added[0] || null };
        const list = { querySelectorAll: () => chips };
        const els = { 'sk-reqs': wrap, 'text-requests-list': list,
            'text-requests': { style: { display: '' }, closest: () => null, classList: { toggle() {} } } };
        globalThis.document = { getElementById: id => els[id], createElement: () => ({}), body: {} };
        globalThis.getComputedStyle = () => ({ getPropertyValue: () => '186' });
        fitRequestChips();
        console.log(JSON.stringify({ hidden: chips.map(c => c.style.display), id: added[0] && added[0].id, text: added[0] && added[0].textContent,
            title: added[0] && added[0].title }));""")
    # rows: 0, 0, 32, 64, 64 -> three rows; the limit is two; hiding a, b leaves the rows 32 and 64 (+ the button on the row of its own)
    assert got["id"] == "req-fold"
    assert got["hidden"][3] != "none" and got["hidden"][4] != "none"          # the two that wait stay
    assert got["hidden"][0] == "none"                                          # the oldest applied one folds first
    assert got["text"].endswith(" earlier") and "more: a" in got["title"]


def test_the_marks_have_two_counters_and_the_pinned_sentence_and_bars_with_a_ghost():
    page = _c_page()
    assert page.count('id="example-marks-count"') == 1 and "No marks in this round yet." in page
    assert 'id="example-stats" aria-hidden="true"' in page and page.count("sk-stat ") == 2
    assert 'id="example-bars"' in page and "Mark a movie and the concepts it moves appear here as bars." in page
    # the counters are display only: nothing in them can take a click
    stats = page[page.index('id="example-stats"'):page.index('id="example-bars"')]
    assert not re.search(r"<(button|a|input|select|textarea)\b|role=|tabindex|data-log-control", stats)
    # the counters change where the sentence changes, from the same marks
    bars = _function_source("renderExampleBars")
    assert "renderMarkStats();" in bars and "marksCountText(exampleMarks, blockMarks)" in bars
    stats_fn = _function_source("renderMarkStats")
    assert "exampleMarksPayload(exampleMarks)" in stats_fn and "<button" not in stats_fn


@needs_node
def test_the_counters_of_the_marks_count_like_the_sentence():
    got = _node(_function_source("exampleMarksPayload") + _function_source("marksCountText") + """
        const marks = { 5: 1, 7: 1, 9: -1, 11: 0 };
        console.log(JSON.stringify([marksCountText(marks, { more: 0, less: 0 }), exampleMarksPayload(marks).length]));""")
    assert got[0] == "In this round: 2 “more like this”, 1 “less like this”." and got[1] == 3


def test_the_ghost_bars_show_until_the_first_bar_and_the_page_has_one_heading_for_them():
    for page in (_t_page(), _c_page()):
        assert page.count('class="sk-ghost" aria-hidden="true"') == 1
    assert "body.steer-page .detected-tags:not(:empty) ~ .sk-ghost { display: none; }" in SECTION11
    assert "body.steer-page .bars-heading { display: none; }" in SECTION11         # the script's own heading is not shown twice
    assert "MutationObserver(() => fitBars(box))" in SRC                            # a bar list written from anywhere is fitted


def test_the_marks_and_the_tick_sit_where_the_mock_up_puts_them_and_the_marks_are_a_plus_and_a_minus():
    tick = SECTION11[SECTION11.index("body.steer-page .rec-card.selected .rec-poster::before {"):][:200]
    badge = SECTION11[SECTION11.index("body.steer-page .rec-card.marked-more .rec-poster::after, body.steer-page .rec-card.marked-less .rec-poster::after {"):][:240]
    assert "top: 6px; right: 6px; width: 24px" in tick and "top: 6px; left: 6px; width: 22px" in badge
    assert "linear-gradient(currentColor, currentColor) center / 1.7px 10px no-repeat" in SECTION11        # the plus has a stroke up and down
    bar = _function_source("markBarHtml")
    assert "'More like this'" in bar and "'Less like this'" in bar and 'class="mark-btn ${cls}' in bar     # words and classes as before


def test_the_text_and_the_marks_zone_follow_the_stylesheets_two_columns_and_the_names_stay_in_the_app():
    for rule in ("body.steer-page .steering-lock-target > .text-steering, body.steer-page .steering-lock-target > .example-steering {",
                 "grid-template-columns: minmax(0, 1.08fr) minmax(0, 1fr)",
                 "body.steer-page #text-requests-list { display: contents; }",
                 "body.steer-page .sk-reqs.sk-open {"):
        assert rule in SECTION11, rule
    # the ids the script writes display on keep their own display (A0.6): CSS gives them none
    for ident in ("#text-requests {", "#text-steering-no-match {", "#text-reading {"):
        assert ident not in SECTION11.replace("body.steer-page #text-steering-no-match, body.steer-page #text-steering-no-match.alert {", "")


def test_the_modes_the_study_does_not_use_still_render_in_the_console_frame():
    """Not designed, only checked to render (BUILD_PLAN A0.14): no steering control, the text variant without the bridge,
    a study that shows the history panel."""
    none = _markup(_render("none", ["reset"], block_goal="G"))
    assert 'id="steering-panel"' in none and "This approach uses movie selection only." in none and 'id="text-input"' not in none
    plain = _markup(_render("text", ["text", "reset"], block_goal="G", previous_text_query="dark thrillers"))
    assert 'id="text-input"' in plain and "Your request in force:" in plain and "“dark thrillers”" in plain and 'id="slider-readonly-note"' in plain
    both = _markup(_render("both", ["sliders", "text", "reset"], block_goal="G"))
    assert 'id="text-input"' in both and 'id="sliders-container"' in both
    hist = _markup(_render("sliders", ["sliders", "reset"], block_goal="G", show_steering_history=True))
    assert 'id="activity-history-panel"' in hist
    assert "body.steer-page #activity-history-panel { display: none !important; }" in SECTION11 or "#activity-history-panel" in SECTION11


def test_no_condition_name_reaches_a_participant_page_next_to_the_block_label():
    pages = {"S": _markup(_render("sliders", ["sliders", "reset"], block_goal="G")), "T": _t_page(), "C": _c_page()}
    for cond, page in pages.items():
        head = page[page.index("<header"):page.index("</header>")]
        assert "Approach A" in head, cond
        text = re.sub(r"<[^>]+>", " ", head)
        for name in ("Sliders", "Text", "Clicks", "Marks", "Examples", "Sliders:", "Marks:"):
            assert name not in text, (cond, name)


def test_the_middle_zone_is_filled_by_one_control_and_several_stack_instead_of_overlapping():
    solo = {"S": _markup(_render("sliders", ["sliders", "reset"], block_goal="G")), "T": _t_page(), "C": _c_page()}
    for cond, page in solo.items():
        assert 'class="steering-lock-target sk-solo" id="steering-lock-target"' in page, cond
    both = _markup(_render("both", ["sliders", "text", "reset"], block_goal="G"))
    plain = _markup(_render("text", ["text", "reset"], block_goal="G", previous_text_query="x"))
    none = _markup(_render("none", ["reset"], block_goal="G"))
    for page in (both, plain, none):
        assert 'class="steering-lock-target" id="steering-lock-target"' in page
    assert "body.steer-page .steering-lock-target.sk-solo > .text-steering" in SECTION11
    assert "body.steer-page .steering-lock-target.sk-solo > .sliders-section { position: absolute; inset: 0;" in SECTION11
