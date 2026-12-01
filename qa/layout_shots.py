#!/usr/bin/env python3
"""Layout prototype shots (layout variant "fit", 2026-12-01): window-only screenshots and browser measurements.

Runs the in-process page runner of qa/ui_inprocess.py (stubbed recommender, no server, no torch) for one participant
per condition (S, T, C) and shoots the steering page in two states at three windows:
  round1: the starting list; round2: the selection of two movies confirmed and the control in use
  (S three sliders moved, T two requests in force with bars, C two movies marked more and one less, with bars).
Also the finish confirmation (T, 1280x600) and the locked state (S, round 2 before the selection is confirmed, 1440x900).
Pictures show the visible window only (what a participant sees without scrolling). metrics.json has, per picture, the
poster size, the title font size, the cards fully in the window, the page scroll, Get Recommendations in the window,
the height of the control region and the console errors.

    python qa/layout_shots.py --out DIR --work DIR [--prefix fit]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ui_inprocess as U  # noqa: E402

WINDOWS = ((1440, 900), (1366, 650), (1280, 600))

MEASURE_JS = r"""() => {
  const rect = e => e ? e.getBoundingClientRect() : null;
  const vis = e => { if (!e) return false; const cs = getComputedStyle(e);
    if (cs.display === 'none' || cs.visibility === 'hidden') return false; const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const vw = innerWidth, vh = innerHeight;
  window.scrollTo({top: 0, behavior: 'instant'});
  const cards = Array.from(document.querySelectorAll('.recommendations-scroll .rec-card'));
  const dockTop = (() => { const d = document.querySelector('.control-column'); const r = d && d.getBoundingClientRect();
    return r && r.height > 0 && r.top < vh ? r.top : vh; })();
  const inside = r => r.top >= -0.5 && r.left >= -0.5 && r.bottom <= Math.min(vh, dockTop) + 0.5 && r.right <= vw + 0.5;
  const p = cards.length ? rect(cards[0].querySelector('.rec-poster')) : null;
  const t = cards.length ? cards[0].querySelector('.rec-title') : null;
  const tf = cards.length ? cards.map(c => parseFloat(getComputedStyle(c.querySelector('.rec-title')).fontSize)) : [];
  const apply = document.getElementById('apply-btn'), ar = rect(apply);
  const dock = document.querySelector('.control-column'), panel = document.getElementById('steering-panel');
  const dr = rect(dock);
  // titles: at most two lines, no word cut (a word wider than the box, or text hidden by the clamp)
  const lines = cards.map(c => { const e = c.querySelector('.rec-title'); const lh = parseFloat(getComputedStyle(e).lineHeight);
    return Math.round(e.scrollHeight / lh); });
  // a word (split at spaces and hyphens, as the browser may wrap) wider than the title box is broken in the middle
  const probe = document.createElement('span');
  probe.style.cssText = 'position:absolute;visibility:hidden;white-space:nowrap;left:-9999px';
  document.body.appendChild(probe);
  const brokenWords = [];
  cards.forEach(c => { const e = c.querySelector('.rec-title'); const cs = getComputedStyle(e);
    probe.style.font = cs.font; probe.style.letterSpacing = cs.letterSpacing;
    const cw = e.clientWidth; const tokens = (e.textContent || '').split(/[\s]+/);
    tokens.forEach(t => { probe.textContent = t; if (probe.getBoundingClientRect().width > cw + 0.5) brokenWords.push(t); }); });
  probe.remove();
  const cutWord = brokenWords.length;
  const dispLines = cards.map(c => { const e = c.querySelector('.rec-title'); return Math.round(e.clientHeight / parseFloat(getComputedStyle(e).lineHeight)); });
  const hiddenText = cards.filter(c => { const e = c.querySelector('.rec-title'); return e.scrollHeight > e.clientHeight + 1; }).length;
  // everything in the control region must be inside the window and not wider than the window
  const footer = document.getElementById('control-footer'), fr = rect(footer);
  const sc = document.scrollingElement;
  const over = [];
  ['#control-footer', '#apply-btn', '#undo-btn', '#reset-all-btn', '#finish-early-btn', '#text-input', '#parse-text-btn',
   '#feature-search-input', '#detected-tags-container'].forEach(s => { const e = document.querySelector(s);
      if (e && vis(e)) { const r = e.getBoundingClientRect(); if (r.right > vw + 0.5 || r.bottom > vh + 0.5 || r.left < -0.5) over.push(s); } });
  return {
    window: [vw, vh],
    poster_w: p ? Math.round(p.width * 10) / 10 : null, poster_h: p ? Math.round(p.height * 10) / 10 : null,
    card_w: cards.length ? Math.round(rect(cards[0]).width * 10) / 10 : null,
    title_px: tf.length ? Math.min(...tf) : null,
    title_lines_max: dispLines.length ? Math.max(...dispLines) : null, broken_words: brokenWords.slice(0, 6),
    titles_word_overflow: cutWord, titles_clamped: hiddenText,
    n_cards: cards.length,
    cards_fully_visible: cards.filter(c => inside(c.getBoundingClientRect())).length,
    page_scroll_px: Math.max(0, sc.scrollHeight - vh),
    page_scroll_x_px: Math.max(0, sc.scrollWidth - vw),
    get_recs_fully_visible: !!(ar && ar.top >= 0 && ar.bottom <= vh && ar.left >= 0 && ar.right <= vw),
    control_height: dr ? Math.round(dr.height) : null,
    control_top: dr ? Math.round(dr.top) : null,
    footer_h: fr ? Math.round(fr.height) : null,
    outside_window: over,
    panel_class: panel ? panel.className : null,
  };
}"""


class Shooter:
    def __init__(self, page, out: Path, prefix: str, console: list):
        self.page, self.out, self.prefix, self.console = page, out, prefix, console
        self.metrics: dict = {}
        self.seen = 0

    def shot(self, cond, state, size, name=None):
        page = self.page
        w, h = size
        page.set_viewport_size({"width": w, "height": h})
        page.wait_for_timeout(450)
        page.mouse.move(0, 0)
        m = page.evaluate(MEASURE_JS)
        key = name or "%s_%s_%s_%dx%d" % (self.prefix, cond, state, w, h)
        errs = [c for c in self.console[self.seen:] if c.get("type") in ("error", "pageerror", "requestfailed")]
        self.seen = len(self.console)
        m["console_errors"] = [c.get("text", "")[:200] for c in errs]
        m["condition"], m["state"], m["window_requested"] = cond, state, "%dx%d" % size
        page.screenshot(path=str(self.out / (key + ".png")), full_page=False, animations="disabled")
        self.metrics[key] = m
        print("[fit] %s poster %sx%s cards_in %s scroll %s apply %s" % (
            key, m["poster_w"], m["poster_h"], m["cards_fully_visible"], m["page_scroll_px"], m["get_recs_fully_visible"]), flush=True)


def run_condition(browser, app, guid, cond, out, prefix, errors, console_all):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    ctx.route(U.ORIGIN + "/**", U.InProcess(app, errors))
    page = ctx.new_page()
    console = []
    page.on("console", lambda m: console.append({"type": m.type, "text": m.text[:300]}) if m.type == "error" else None)
    page.on("pageerror", lambda e: console.append({"type": "pageerror", "text": str(e)[:300]}))
    page.on("requestfailed", lambda r: console.append({"type": "requestfailed", "text": r.url[:200]}))
    U.fix_block_order(",".join([cond.lower()] + [x for x in "stc" if x != cond.lower()]), U.CONFIG)
    page.goto(U.ORIGIN + "/sae_steering/join?guid=%s" % guid, wait_until="commit")
    page.wait_for_selector("#startStudyButton")
    page.check("#consentCheckbox")
    page.click("#startStudyButton")
    page.wait_for_url(lambda u: "/preference-elicitation" in u, timeout=60000)
    page.wait_for_function("() => document.querySelectorAll('.movie-card').length >= 5", timeout=60000)
    page.wait_for_timeout(800)
    cards = page.locator(".movie-card")
    for i in (0, 3, 5, 7, 9):
        cards.nth(i).click()
        page.wait_for_timeout(100)
    page.click("button[name=finish_elicitation]")
    page.wait_for_url(lambda u: "/sae_steering/goal" in u or "/sae_steering/steering" in u, timeout=60000)
    U.arrive(page)
    if "/sae_steering/goal" in page.url:
        page.wait_for_selector("#goal")
        page.fill("#goal", U.GOAL)
        with page.expect_navigation(wait_until="commit"):
            page.click("#goalSubmit")
        U.arrive(page)
    page.wait_for_selector(".rec-card", timeout=60000)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.wait_for_timeout(800)
    got = U.condition_of(page)
    assert got == cond, (got, cond)
    S = Shooter(page, out, prefix, console)
    S.seen = len(console)

    for size in WINDOWS:
        S.shot(cond, "round1", size)

    # round 1 steering, then the second list
    page.set_viewport_size({"width": 1440, "height": 900})
    page.wait_for_timeout(300)
    if cond == "S":
        sliders = page.locator("#sliders-container input.slider-control")
        for idx, key, presses in ((0, "ArrowRight", 12), (1, "ArrowLeft", 8)):
            s = sliders.nth(idx)
            s.focus()
            for _ in range(presses):
                s.press(key)
    elif cond == "T":
        page.fill("#text-input", U.TEXT_REQUEST)
        with page.expect_response(lambda r: "/parse-text-steering" in r.url):
            page.click("#parse-text-btn")
        page.wait_for_timeout(500)
    else:
        free = [i for i, sel in enumerate(page.evaluate(
            "() => Array.from(document.querySelectorAll('.recommendations-scroll .rec-card')).map(c => c.classList.contains('selected'))"))
            if not sel][:3]
        for i, which in zip(free, (".mark-more", ".mark-more", ".mark-less")):
            with page.expect_response(lambda r: "/example-mark" in r.url):
                page.locator(".recommendations-scroll .rec-card").nth(i).locator(which).click()
            page.wait_for_timeout(200)
    U.get_recommendations(page)
    page.wait_for_timeout(800)

    # round 2, selection not yet confirmed (the locked state)
    if cond == "S":
        S.shot(cond, "locked", (1440, 900), name="%s_S_locked_1440x900" % prefix)
    U.select_cards(page, 2)
    U.approve(page)
    page.wait_for_timeout(500)
    if cond == "S":
        sliders = page.locator("#sliders-container input.slider-control")
        for idx, key, presses in ((0, "ArrowRight", 10), (2, "ArrowLeft", 6), (4, "ArrowRight", 14)):
            s = sliders.nth(idx)
            s.focus()
            for _ in range(presses):
                s.press(key)
            page.wait_for_timeout(100)
        page.evaluate("() => document.activeElement && document.activeElement.blur()")
    elif cond == "C":
        free = [i for i, sel in enumerate(page.evaluate(
            "() => Array.from(document.querySelectorAll('.recommendations-scroll .rec-card')).map(c => c.classList.contains('selected'))"))
            if not sel][:3]
        for i, which in zip(free, (".mark-more", ".mark-more", ".mark-less")):
            with page.expect_response(lambda r: "/example-mark" in r.url):
                page.locator(".recommendations-scroll .rec-card").nth(i).locator(which).click()
            page.wait_for_timeout(200)
    page.wait_for_timeout(300)
    for size in WINDOWS:
        S.shot(cond, "round2", size)
    if cond == "T":
        page.set_viewport_size({"width": 1280, "height": 600})
        page.wait_for_timeout(300)
        page.click("#finish-early-btn")
        page.wait_for_selector("#finish-confirm:not([hidden])")
        S.shot(cond, "finish", (1280, 600), name="%s_T_finish_1280x600" % prefix)
        page.click("#finish-no-btn")
    ctx.close()
    console_all.extend(console)
    return S.metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--prefix", default="fit")
    ap.add_argument("--conds", default="S,T,C")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    app = U.build_app(work, U.CONFIG)
    guid, _conf = U.create_study(app, U.CONFIG)
    errors, console_all, metrics = [], [], {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for cond in args.conds.split(","):
            metrics.update(run_condition(browser, app, guid, cond, out, args.prefix, errors, console_all))
        browser.close()
    cache = (U.REPO / "server" / "cache" / "sae_steering" / guid).resolve()
    if cache.parent == (U.REPO / "server" / "cache" / "sae_steering").resolve() and cache.is_dir():
        shutil.rmtree(cache)
    (out / "metrics.json").write_text(json.dumps({"pictures": metrics, "app_errors": [str(e)[:300] for e in errors],
                                                  "console_errors_total": len(console_all), "console_errors_text": [c.get("text", "")[:200] for c in console_all]}, indent=1), encoding="utf-8")
    print("[fit] done: %d pictures, %d app errors, %d console errors" % (len(metrics), len(errors), len(console_all)))


if __name__ == "__main__":
    main()
