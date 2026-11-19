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


@pytest.mark.parametrize("page", PAGES)
def test_every_page_links_the_one_stylesheet_last_in_its_head(page):
    src = (ROOT / page).read_text(encoding="utf-8")
    head = src[: src.index("</head>")]
    assert "study.css" in head
    # nothing that styles the page comes after it
    tail = head[head.index("study.css"):]
    assert "<style" not in tail and 'rel="stylesheet"' not in tail.split("\n", 1)[1]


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
    white = "#ffffff"
    assert _contrast(_token("ink"), white) >= 7
    for name in ("muted", "action", "action-hover", "pos", "neg"):
        assert _contrast(_token(name), white) >= 4.5, name
        assert _contrast(_token(name), _token("g-alt")) >= 4.5, name
    assert _contrast(white, _token("action")) >= 4.5  # the primary button's label


def test_one_scale_one_button_one_focus_ring_and_no_violet():
    for token in ("--s-1", "--s-8", "--t-h1", "--t-body", "--t-label", "--btn-h", "--r-sm", "--r-md", "--r-lg"):
        assert token + ":" in CSS
    assert ":focus-visible" in CSS and "outline: 2px solid var(--action)" in CSS
    assert "prefers-reduced-motion" in CSS
    for colour in re.findall(r"#[0-9a-fA-F]{6}\b", CSS):  # OKLCH-ish check: no hue between violet and magenta
        r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
        assert not (b > g + 30 and r > g + 30), colour
