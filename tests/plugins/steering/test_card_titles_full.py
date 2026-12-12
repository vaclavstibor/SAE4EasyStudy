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
