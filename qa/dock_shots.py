#!/usr/bin/env python3
"""Layout prototype shots (dock variant, 2026-12-01): window-only screenshots and measured geometry of the steering page.

Runs the in-process page runner of qa/ui_inprocess.py (stubbed recommender, no server, no torch) and replaces its
per-block walk with: for each condition (S, T, C) the starting list (round1) and round 2 (two movies selected and
confirmed, the control in use), each shot at 1440x900, 1366x650 and 1280x600 (the visible window only), plus the
locked state (S, 1440x900) and the finish confirmation (T, 1280x600). Writes dock_<S|T|C>_<round1|round2>_<WxH>.png
and metrics.json into --pics.

    python qa/dock_shots.py --pics DIR --work WORKDIR --scratch SCRATCHDIR [--prefix dock]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui_inprocess as ui  # noqa: E402

WINDOWS = ((1440, 900), (1366, 650), (1280, 600))
METRICS = """() => {
  const q = s => document.querySelector(s);
  const vw = innerWidth, vh = innerHeight;
  const dockEl = q('.control-column'), dock = dockEl.getBoundingClientRect();
  const head = q('.list-head').getBoundingClientRect();
  const cards = [...document.querySelectorAll('.recommendations-scroll .rec-card')];
  const vis = cards.filter(c => { const r = c.getBoundingClientRect();
    return r.top >= head.bottom - 0.5 && r.bottom <= dock.top + 0.5 && r.left >= 0 && r.right <= vw; }).length;
  const raw = cards.filter(c => { const r = c.getBoundingClientRect(); return r.top >= 0 && r.bottom <= vh; }).length;
  const p = cards.length ? cards[0].querySelector('.rec-poster').getBoundingClientRect() : {width: 0, height: 0};
  const titles = cards.map(c => c.querySelector('.rec-title')).filter(Boolean);
  const fs = titles.map(t => parseFloat(getComputedStyle(t).fontSize));
  const cv = document.createElement('canvas').getContext('2d');
  let wordsTooWide = 0, clipped = 0;
  titles.forEach(t => { const cs = getComputedStyle(t); cv.font = cs.fontWeight + ' ' + cs.fontSize + ' ' + cs.fontFamily;
    t.textContent.trim().split(/\\s+/).forEach(w => { if (cv.measureText(w).width > t.clientWidth + 0.5) wordsTooWide++; });
    if (t.scrollHeight > t.clientHeight + 1) clipped++; });
  const apply = q('#apply-btn'), ar = apply.getBoundingClientRect();
  const foot = q('#control-footer'), fr = foot.getBoundingClientRect();
  const undo = q('#undo-btn') && q('#undo-btn').getBoundingClientRect(), reset = q('#reset-all-btn') && q('#reset-all-btn').getBoundingClientRect();
  const fin = q('#finish-early-btn'), finr = fin && !fin.hidden ? fin.getBoundingClientRect() : null;
  const inFoot = r => !r || (r.top >= fr.top - 0.5 && r.bottom <= fr.bottom + 0.5 && r.left >= fr.left - 0.5 && r.right <= fr.right + 0.5);
  const cols = {};
  ['.control-head', '#steering-lock-target', '#control-footer'].forEach(s => { const e = q(s); if (e) cols[s] = {scrolls_by: e.scrollHeight - e.clientHeight, w: Math.round(e.clientWidth), h: Math.round(e.clientHeight)}; });
  ['.feature-search-container', '#sliders-container', '#detected-tags-container', '#text-requests', '#example-bars'].forEach(s => { const e = q(s);
    if (e && e.offsetParent) cols[s] = {scrolls_by: e.scrollHeight - e.clientHeight, w: Math.round(e.clientWidth), h: Math.round(e.clientHeight)}; });
  const se = document.scrollingElement;
  const sliders = [...document.querySelectorAll('#sliders-container .slider-card')];
  const target = q('#steering-lock-target').getBoundingClientRect();
  const sliderRows = sliders.filter(c => { const r = c.getBoundingClientRect(); return r.top >= target.top - 0.5 && r.bottom <= target.bottom + 0.5 && r.left >= target.left - 0.5 && r.right <= target.right + 0.5; }).length;
  return {
    window: vw + 'x' + vh,
    poster_w: +p.width.toFixed(1), poster_h: +p.height.toFixed(1),
    title_px_min: Math.min(...fs), title_px_max: Math.max(...fs), cards: cards.length,
    titles_with_word_wider_than_line: wordsTooWide, titles_clipped_at_two_lines: clipped,
    cards_fully_visible: vis, cards_inside_window_raw: raw,
    page_scrolls: se.scrollHeight > vh + 1, page_scroll_px: Math.max(0, se.scrollHeight - vh),
    horizontal_scroll: se.scrollWidth > vw,
    get_recs_fully_in_window: ar.top >= 0 && ar.bottom <= vh && ar.left >= 0 && ar.right <= vw,
    get_recs_inside_footer: inFoot(ar), finish_inside_footer: inFoot(finr),
    undo_reset_one_row: !undo || !reset || Math.abs(undo.top - reset.top) < 2,
    footer_buttons_clipped: foot.scrollHeight > foot.clientHeight + 1,
    control_region_h: Math.round(dock.height), control_region_top: Math.round(dock.top), control_h_share: +(dock.height / vh).toFixed(3),
    sliders_in_dock: sliders.length, slider_cards_fully_in_view: sliderRows,
    columns: cols
  };
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pics", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--prefix", default="dock")
    a = ap.parse_args()
    pics = Path(a.pics)
    pics.mkdir(parents=True, exist_ok=True)
    state = {"console_seen": 0, "records": []}

    def cap(w, cond, st, windows=WINDOWS, name=None, prep=None):
        page = w.page
        for (ww, hh) in windows:
            page.set_viewport_size({"width": ww, "height": hh})
            page.wait_for_timeout(450)
            page.evaluate("() => window.scrollTo({top: 0, behavior: 'instant'})")
            if prep:
                page.evaluate(prep)
            page.mouse.move(2, 2)
            page.wait_for_timeout(250)
            stem = name or ("%s_%s_%s_%dx%d" % (a.prefix, cond, st, ww, hh))
            fname = stem if name else stem
            if not name:
                fname = stem
            path = pics / (fname + ".png")
            page.screenshot(path=str(path), full_page=False, animations="disabled")
            m = page.evaluate(METRICS)
            cons = w.metrics["console"]
            m["console_errors"] = [c for c in cons[state["console_seen"]:] if c.get("type") in ("error", "pageerror", "requestfailed")]
            state["console_seen"] = len(cons)
            m.update({"file": path.name, "condition": cond, "state": st})
            state["records"].append(m)
            print("[dock] %s" % path.name, flush=True)
        page.set_viewport_size({"width": 1440, "height": 900})
        page.wait_for_timeout(250)

    def move_sliders(page, idxs):
        sl = page.locator("#sliders-container input.slider-control")
        for idx, key, n in idxs:
            s = sl.nth(idx)
            s.focus()
            for _ in range(n):
                s.press(key)
        page.wait_for_timeout(200)
        page.evaluate("() => document.activeElement && document.activeElement.blur()")

    def my_block(w, pos):
        page = w.page
        page.wait_for_selector(".rec-card", timeout=60000)
        w.settle()
        c = ui.condition_of(page)
        cap(w, c, "round1")
        # round 1 steering, only to reach round 2
        if c == "S":
            move_sliders(page, [(0, "ArrowRight", 12), (1, "ArrowLeft", 8)])
        elif c == "T":
            page.fill("#text-input", ui.TEXT_REQUEST)
            with page.expect_response(lambda r: "/parse-text-steering" in r.url):
                page.click("#parse-text-btn")
            page.wait_for_timeout(500)
        else:
            free = list(range(0, 3))
            for i, which in zip(free, (".mark-more", ".mark-more", ".mark-less")):
                with page.expect_response(lambda r: "/example-mark" in r.url):
                    page.locator(".recommendations-scroll .rec-card").nth(i).locator(which).click()
                page.wait_for_timeout(200)
        ui.get_recommendations(page)
        w.settle()
        # round 2: locked first (S only), then two movies selected and confirmed, the control in use
        if c == "S":
            cap(w, c, "round2locked", windows=((1440, 900),), name="%s_S_locked_1440x900" % a.prefix)
        ui.select_cards(page, 2)
        ui.approve(page)
        w.settle(300)
        if c == "S":
            move_sliders(page, [(2, "ArrowRight", 14), (3, "ArrowLeft", 10), (4, "ArrowRight", 6)])
        elif c == "C":
            for i, which in ((4, ".mark-more"), (5, ".mark-more"), (6, ".mark-less")):
                with page.expect_response(lambda r: "/example-mark" in r.url):
                    page.locator(".recommendations-scroll .rec-card").nth(i).locator(which).click()
                page.wait_for_timeout(200)
        cap(w, c, "round2")
        if c == "T":
            page.click("#finish-early-btn")
            page.wait_for_selector("#finish-confirm:not([hidden])")
            cap(w, c, "finish_confirm", windows=((1280, 600),), name="%s_T_finish_confirm_1280x600" % a.prefix)
            page.click("#finish-no-btn")
        # finish the block: round 2 list, then the last selections
        ui.get_recommendations(page)
        w.settle()
        ui.select_cards(page, 1)
        ui.approve(page)
        if not page.locator("#steering-lock-message.visible").count():
            ui.get_recommendations(page)
            w.settle()
            ui.select_cards(page, 1)
            ui.approve(page)
        page.wait_for_selector("#steering-lock-message.visible")
        if pos == 0:
            cap(w, c, "block_complete", windows=((1440, 900),), name="%s_%s_complete_1440x900" % (a.prefix, c))
        with page.expect_navigation(wait_until="commit"):
            page.locator(".lock-msg-btn:visible").first.click()
        ui.arrive(page)
        return c + str(pos + 1)

    def quiet(self, name, *args, **kw):
        self.n += 1
        return name

    ui.block = my_block
    ui.Walk.shoot = quiet
    ui.Walk.tab_order = lambda self, *a_, **k: None
    ap2 = argparse.Namespace(out=a.scratch, config=str(ui.CONFIG), work=a.work, order="s,c,t")
    ui.CHECK["on"] = False
    rc = ui.walk(ap2)
    Path(pics / "metrics.json").write_text(json.dumps({"pictures": state["records"], "runner_exit": rc}, indent=1))
    print("[dock] done, %d pictures" % len(state["records"]))


if __name__ == "__main__":
    main()
