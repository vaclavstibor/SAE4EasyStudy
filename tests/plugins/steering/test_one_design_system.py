"""One stylesheet for every page (server/static/study.css; app session 2026-11-19, step 5). Runs without a browser:
the browser checks (screenshots at 375/768/1280/1920) are in qa/MAC_COMMANDS_sim.md."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3] / "server"
CSS = (ROOT / "static" / "study.css").read_text(encoding="utf-8")
PAGES = [
    "platform/participant_flow/templates/header.html",  # join, elicitation, goal, questionnaires, final page, errors
    "plugins/steering/templates/study_intro.html",       # consent
    "plugins/steering/templates/steering_interface.html",  # both conditions
    "plugins/steering/templates/sae_steering_create.html",  # study configuration
    "plugins/steering/templates/sae_steering_results.html",  # results and monitor
    "platform/web/templates/administration.html",  # admin dashboard
    "platform/web/templates/login.html",
    "platform/web/templates/signup.html",
    "platform/web/templates/notify.html",
]


RESEARCHER_PAGES = {
    "plugins/steering/templates/sae_steering_create.html", "plugins/steering/templates/sae_steering_results.html",
    "platform/web/templates/administration.html", "platform/web/templates/login.html",
    "platform/web/templates/signup.html", "platform/web/templates/notify.html",
}


@pytest.mark.parametrize("page", PAGES)
def test_every_page_links_the_one_stylesheet_last_in_its_head(page):
    """study.css last on the participant pages; on the researcher pages study.css and then admin.css (their own rules,
    2026-11-28), nothing after it."""
    src = (ROOT / page).read_text(encoding="utf-8")
    head = src[: src.index("</head>")]
    assert "study.css" in head
    last = "admin.css" if page in RESEARCHER_PAGES else "study.css"
    assert ("admin.css" in head) == (page in RESEARCHER_PAGES), page
    if page in RESEARCHER_PAGES:
        assert head.index("study.css") < head.index("admin.css")
    # nothing that styles the page comes after it
    tail = head[head.index(last):]
    assert "<style" not in tail and 'rel="stylesheet"' not in tail.split("\n", 1)[1]


def test_the_researcher_rules_live_in_admin_css_only():
    """The participant pages' stylesheet holds no researcher rule; every admin.css rule is scoped to a researcher page
    (body.r-page), so a researcher rule can never reach a participant page."""
    admin = (ROOT / "static" / "admin.css").read_text(encoding="utf-8")
    for marker in (".r-page", ".results-page", ".admin-shell", ".create-page", ".study-row", ".auth-page", ".hero-card"):
        assert marker not in CSS, marker
    body = re.sub(r"/\*.*?\*/", "", admin, flags=re.S)
    body = re.sub(r"@media[^{]*\{", "", body)
    for block in re.findall(r"([^{}]+)\{[^{}]*\}", body):
        for selector in block.split(","):
            selector = selector.strip()
            if selector:
                assert selector.startswith(("body.r-page", ".r-page", ".results-page")), selector


def test_participant_pages_are_built_on_the_shared_header():
    for page in ("goal_entry.html", "participation_refused.html"):
        assert "{% include 'header.html' %}" in (ROOT / "plugins/steering/templates" / page).read_text(encoding="utf-8")


def _luminance(hex_colour):
    rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a, b):
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _token(name):
    return re.search(r"--%s:\s*(#[0-9a-fA-F]{6})" % re.escape(name), CSS).group(1)


def test_text_and_accent_colours_have_accessible_contrast():
    """The approved design's tokens (rebuild 2026-11-28): text and the accents on white and on the page background."""
    white = "#ffffff"
    assert _contrast(_token("ink"), white) >= 7
    for name in ("muted", "accent", "accent-hover", "ok", "more", "less", "danger"):
        assert _contrast(_token(name), white) >= 4.5, name
        assert _contrast(_token(name), _token("bg")) >= 4.5, name
    assert _contrast(white, _token("accent")) >= 4.5  # the primary button's label
    # the faint grey is for secondary labels only (group labels, the 0.00 of an unmoved slider, the counter): 3:1
    assert _contrast(_token("faint"), white) >= 3


def test_one_scale_one_button_one_focus_ring_and_no_violet():
    for token in ("--bg", "--surface", "--line", "--line-strong", "--ink", "--muted", "--faint", "--accent", "--ok",
                  "--more", "--less", "--r-s", "--r-m"):
        assert token + ":" in CSS
    assert ":focus-visible" in CSS and "outline: 2px solid var(--accent)" in CSS
    # one button system: default, primary, quiet (the approved mockup)
    for rule in ("html .btn {", "html .btn.primary {", "html .btn.quiet {"):
        assert rule in CSS
    assert "prefers-reduced-motion" in CSS
    for colour in re.findall(r"#[0-9a-fA-F]{6}\b", CSS):  # OKLCH-ish check: no hue between violet and magenta
        r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
        assert not (b > g + 30 and r > g + 30), colour


PARTICIPANT_PAGES = [
    "platform/participant_flow/templates/header.html",
    "platform/participant_flow/templates/join.html",
    "platform/participant_flow/templates/preference_elicitation.html",
    "platform/participant_flow/templates/final_questionnaire.html",
    "platform/participant_flow/templates/finish.html",
    "platform/participant_flow/templates/error.html",
    "plugins/steering/templates/study_intro.html",
    "plugins/steering/templates/goal_entry.html",
    "plugins/steering/templates/participation_refused.html",
    "plugins/steering/templates/steering_interface.html",
]


@pytest.mark.parametrize("page", PARTICIPANT_PAGES)
def test_participant_pages_have_no_style_block_of_their_own_and_one_top_bar(page):
    """Rebuild to the approved mockups (2026-11-28): the look lives in study.css only (no second system in the pages),
    and every participant page has the top bar (the shared header's, or its own on the consent and steering pages)."""
    src = (ROOT / page).read_text(encoding="utf-8")
    assert "<style" not in src, page
    if page.endswith("header.html"):
        assert '<header class="pbar">' in src
    elif page.endswith(("study_intro.html", "steering_interface.html")):
        assert '<header class="pbar">' in src or '<div class="pbar">' in src   # the steering page: the same .pbar inside its sticky head
    else:
        assert "{% set bar_where" in src.split("{% include 'header.html' %}")[0], page
