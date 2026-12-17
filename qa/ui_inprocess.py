#!/usr/bin/env python3
"""Screenshots of every participant page in a real headless Chromium, with NO server (UI review 2026-11-28).

The Flask app runs in-process. Playwright's Chromium is driven over its pipe (nothing listens on a port) and a
request interceptor answers every request for the fake origin http://app.local/ by calling the app through
Flask's test client (pages, static files, form posts, redirects, the page's fetch calls). Cookies live in the
test client's jar; the browser never sees them. Everything else (the CDN scripts and styles the templates load)
goes to the network as usual.

The recommender is stubbed as in qa/simulate_study.py --fake-recommender (no torch), then made closer to the
real app so the pages can be judged:
- the real MovieLens catalogue (titles, genres, plots, local posters from server/static/datasets/.../img);
- recommendations: 20 popular movies with a poster, never repeated within a run (the real app never repeats
  a movie in a block either); they do NOT follow the steering (the real ones do). The starting list of a block is
  the same 20 movies in every block, as in the real app (it follows the liked movies alone), so that the selection
  filled in from an earlier block shows (2026-12-17);
- S: the first slider screen = the 16 global top concepts of the study's slider pool (real labels and
  descriptions; the real app picks 16 personalised ones), and the screen does not change between rounds;
- T: the read-only bars show real concept labels picked by word overlap with the request (a stand-in for the
  text bridge); a request without content words ("please") finds nothing, as in the simulator;
- C: the real click-step numerics on random vectors with real concept labels (the bars do not match the movies).

Writes NN_<step>_<width>.png and NN_<step>.html (the DOM at that moment) into --out, plus metrics.json
(geometry, tab order, contrast, console errors). --rerender DIR re-renders saved HTML files with the current
CSS (JavaScript off), for fast CSS loops in a later phase.

--check (UI fix, 2026-11-28; updated for the rebuild to the approved mockups, the same day) adds regression checks and
exits non-zero when one fails: in S and T all 20 posters of a list are inside a 1440x900 window without scrolling (the
bottom of the 20th card above the window's bottom); whenever the "nothing was changed" note shows, the list spans its
whole column and its first card takes a click; Get Recommendations is inside the viewport at 1440x900, 1280x800,
1366x768 and the two low windows in S, T and C (at the top of the page and scrolled to its end), the control area
shows at least 100 px; complete slider rows in view after step 1 (MIN_SLIDER_CARDS); no element of the right column
(or a toast) overlaps the list; the locked step 2's text has a contrast of at least 4.5:1; every ranking button is at
least 38 px high; no console errors. The results go to metrics.json ("checks") and checks.txt. The steering pages are also shot at 1366x768
(_1366, the window only) and at two low windows (_1366x650, _1280x600); --order fixes the block order (default s,c,t,
the order of the phase-1 shots, so the file names match).

    python qa/ui_inprocess.py --out qa/screenshots/2026-11-28
    python qa/ui_inprocess.py --check --out qa/screenshots/2026-11-28-after
    # the researcher pages; --admin-form makes the studies THROUGH the create form and checks what it stored
    python qa/ui_inprocess.py --admin-form --out qa/screenshots/2026-11-28-admin-after --work /tmp/admin_db
    python qa/ui_inprocess.py --rerender qa/screenshots/2026-11-28 --out /tmp/rerender

Environment (the container, no torch): a uv venv with playwright==1.65.2 (it ships Chromium 1255, already in
~/.cache/ms-playwright) and the light app dependencies (flask, flask-sqlalchemy, flask-login, flask-session,
flask-wtf, cachelib, cachetools, is-safe-url, sqlalchemy, polars, beautifulsoup4, pandas, scipy, cinemagoer,
pillow, requests, scikit-learn, numpy). Run it from a scratch folder (cinemagoer leaves a cinemagoer.db in the
working directory). The test databases go to --work; the study's questionnaire copy under server/cache/sae_steering/
<guid> is removed at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
import time
import types
from pathlib import Path
from urllib.parse import urljoin, urlparse

REPO = Path(__file__).resolve().parents[1]
QA = REPO / "qa"
ORIGIN = "http://app.local"
CONFIG = QA / "configs" / "study_s_t_c.json"
HEIGHTS = {1440: 900, 1280: 800, 1366: 768, 768: 1024, 1920: 1080, 375: 812}
WIDE = (1440, 1280)
LAPTOP = 1366                  # the steering pages are also shot (and checked) at 1366x768
STEER = WIDE + (LAPTOP,)
NARROW = 768
# a 1366x768 laptop leaves about 650 px of window height inside the browser; the lowest window the gate admits
LOW_WINDOWS = ((1366, 650), (1280, 600))
WINDOWS = ((1440, 900),) + LOW_WINDOWS   # window-only shots of the steering states in rounds 1 and 2
# S after step 1: complete slider rows in view at the top of the control area, at least (rebuild 2026-11-28: 6 at
# 1440x900, 3 at the low windows, 4 at 1366x650 where it fits without text under 12 px)
MIN_SLIDER_CARDS = {(1440, 900): 6, (1366, 650): 4, (1280, 600): 3}
CHECK = {"on": False}
CARD_COUNTS = {}   # "WxH" -> [(state, complete slider cards in view)]
# T after Apply: the page scrolls its control area to the bars (or to the "Nothing found" warning) at the participant's
# window size; the walk applies at 1440x900, so each shot repeats that scroll at its own size
T_IN_VIEW = """() => { const area = document.getElementById('steering-lock-target'); if (!area) return;
  const warn = document.getElementById('text-steering-no-match');
  const target = warn && warn.style.display !== 'none' ? warn : document.getElementById('detected-tags-container');
  area.scrollTop = 0; if (target && target.children.length + (target === warn ? 1 : 0)) target.scrollIntoView({block: 'nearest'}); }"""
CHECKS = []   # one dict per check: {"what", "where", "ok", "detail"}
GOAL = "Something light and funny for a Friday evening, but not childish"
TEXT_REQUEST = "a bit more drama, no horror at all"   # the approved mockup's request (steer_t)
TEXT_NOTHING = "please"

METRICS_JS = r"""() => {
  const box = sel => { const e = document.querySelector(sel); if (!e) return null;
    const r = e.getBoundingClientRect(); const cs = getComputedStyle(e);
    return {x: Math.round(r.left + scrollX), y: Math.round(r.top + scrollY), w: Math.round(r.width),
            h: Math.round(r.height), position: cs.position, display: cs.display}; };
  const cards = Array.from(document.querySelectorAll('.recommendations-scroll .rec-card, .movie-card'));
  const tops = cards.map(c => Math.round(c.getBoundingClientRect().top + scrollY));
  const firstTop = tops.length ? Math.min(...tops) : null;
  const perRow = tops.filter(t => Math.abs(t - firstTop) < 4).length;
  const sel = ['.page-header', '.steering-layout', '.recommendations-section', '.control-column', '#approval-card',
    '#approve-preferences-btn', '#steering-panel', '.steering-instructions', '#sliders-container', '#text-input',
    '#parse-text-btn', '#detected-tags-container', '#example-steering', '#example-bars', '#feature-search-input',
    '#control-bar', '#apply-btn', '#activity-history-panel', '#no-change-note', '#goal-reminder',
    '.recommendations-scroll', '#questionnaireForm', '#questionnaireSubmit', '#startStudyButton',
    'button[name=finish_elicitation]', '#goal', '#goalSubmit'];
  const boxes = {}; sel.forEach(s => { const b = box(s); if (b) boxes[s] = b; });
  const card = cards.length ? cards[0].getBoundingClientRect() : null;
  return {url: location.pathname, docHeight: document.documentElement.scrollHeight, viewport: [innerWidth, innerHeight],
          cards: cards.length, cardsPerRow: perRow, cardSize: card ? [Math.round(card.width), Math.round(card.height)] : null,
          boxes};
}"""

FOOTER_JS = r"""() => {
  const apply = document.getElementById('apply-btn'), fin = document.getElementById('finish-early-btn');
  const footer = document.getElementById('control-footer'), box = document.getElementById('finish-confirm');
  const r = e => { const b = e.getBoundingClientRect(); return {l: Math.round(b.left), t: Math.round(b.top), r: Math.round(b.right),
                                                                b: Math.round(b.bottom), w: Math.round(b.width), h: Math.round(b.height)}; };
  const out = {};
  const fr = r(footer), single = e => e.scrollWidth <= e.clientWidth + 1 && e.getBoundingClientRect().height <= 48;
  if (!fin.hidden && apply && !apply.hidden && apply.offsetParent) {
    const a = r(apply), f = r(fin);
    out.apply = a; out.finish = f;
    // console page (2026-12-02): zone C stacks the two buttons (Get Recommendations above Finish with this list); they may also sit
    // side by side. Kept: both inside the footer, one line each, no wrap or overflow, in the window; new: no overlap, none above the other's top
    const beside = Math.abs(a.t - f.t) <= 2 && a.r <= f.l + 1, stacked = a.b <= f.t + 1 && a.t < f.t;
    out.ok = (beside || stacked) && f.r <= fr.r + 1 && a.r <= fr.r + 1 && a.l >= fr.l - 1 && f.l >= fr.l - 1 && a.t >= fr.t - 1 && f.b <= fr.b + 1 && single(apply) && single(fin)
             && footer.scrollWidth <= footer.clientWidth + 1 && a.b <= innerHeight && f.b <= innerHeight
             && document.documentElement.scrollWidth <= innerWidth;
  } else out.ok = false;
  if (box && !box.hidden) {
    const y = document.getElementById('finish-yes-btn'), n = document.getElementById('finish-no-btn');
    const yr = r(y), nr = r(n), br = r(box);
    out.confirm = {yes: yr, no: nr, box: br, text: document.getElementById('finish-confirm-text').innerText.length};
    out.confirm_ok = yr.b <= innerHeight && nr.b <= innerHeight && yr.r <= fr.r + 1 && nr.r <= fr.r + 1 && br.t >= 0
                     && single(y) && single(n) && footer.scrollWidth <= footer.clientWidth + 1;
  }
  return out; }"""

TAB_ORDER_JS = r"""() => { const e = document.activeElement; if (!e) return null;
  const r = e.getBoundingClientRect(); const cs = getComputedStyle(e);
  return {tag: e.tagName.toLowerCase(), id: e.id || null, cls: (e.className || '').toString().slice(0, 60),
          text: (e.innerText || e.value || e.getAttribute('aria-label') || '').trim().slice(0, 50),
          outline: cs.outlineStyle + ' ' + cs.outlineWidth + ' ' + cs.outlineColor, boxShadow: cs.boxShadow.slice(0, 80),
          y: Math.round(r.top + scrollY)}; }"""

CONTRAST_JS = r"""(selectors) => {
  const parse = c => { const m = c.match(/rgba?\(([^)]+)\)/); if (!m) return null;
    const p = m[1].split(',').map(s => parseFloat(s)); return {r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1}; };
  const lum = c => { const f = v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b); };
  const bgOf = el => { let e = el; while (e) { const c = parse(getComputedStyle(e).backgroundColor);
      if (c && c.a > 0.5) return c; e = e.parentElement; } return {r: 255, g: 255, b: 255, a: 1}; };
  const out = {};
  selectors.forEach(s => { const el = document.querySelector(s); if (!el) return;
    const cs = getComputedStyle(el); const fg = parse(cs.color); const bg = bgOf(el); if (!fg) return;
    const a = lum(fg), b = lum(bg); const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    out[s] = {ratio: Math.round(ratio * 100) / 100, color: cs.color, bg: `rgb(${bg.r}, ${bg.g}, ${bg.b})`,
              size: cs.fontSize, weight: cs.fontWeight, text: (el.innerText || '').trim().slice(0, 40)}; });
  return out; }"""

CONTRAST_SELECTORS = [
    "body", ".page-header h1", ".part-label", ".iteration-badge", ".goal-reminder", ".approval-title",
    ".approval-copy", ".approval-count", "#approve-preferences-btn", ".list-basis-line", ".basis-chip",
    ".steering-header h3", ".steering-instructions", ".slider-label",
    ".slider-description-snippet", ".slider-value", ".slider-local-impact", ".text-steering-label",
    ".text-steering-hint", ".text-steering-example", "#text-input-counter", "#parse-text-btn", ".text-bridge-label",
    ".text-bridge-legend", "#example-marks-count", ".mark-btn", ".mark-btn.active", "#undo-btn", "#reset-all-btn",
    "#apply-btn", ".rec-card .rec-title", ".movie-title", "#feature-search-status",
    ".no-change-note", ".text-requests-note", "#feature-search-btn", ".lock-msg-btn", "#control-state",
]

# the steering page's frame, measured in the real viewport (scrolled to the top and to the end of the page)
FRAME_JS = r"""() => {
  const vis = e => { if (!e) return false; const cs = getComputedStyle(e);
    if (cs.display === 'none' || cs.visibility === 'hidden') return false;
    const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const box = e => { const r = e.getBoundingClientRect(); return {x: Math.round(r.left), y: Math.round(r.top),
    w: Math.round(r.width), h: Math.round(r.height), r: Math.round(r.right), b: Math.round(r.bottom)}; };
  const go = y => window.scrollTo({top: y, behavior: 'instant'});
  const out = {vw: innerWidth, vh: innerHeight};
  const note = document.getElementById('no-change-note');
  out.note = vis(note);
  out.final_locked = !!document.querySelector('.recommendations-section.final-locked');
  const list = document.querySelector('.model-recommendations');
  out.list = list ? box(list) : null;
  const column = document.querySelector('.recommendations-section');
  out.column = column ? box(column) : null;
  // the list is compared with the section's CONTENT width (console page: the section has side padding)
  if (column) { const cs0 = getComputedStyle(column); out.column.inner_w = Math.round(column.getBoundingClientRect().width
    - parseFloat(cs0.paddingLeft) - parseFloat(cs0.paddingRight) - parseFloat(cs0.borderLeftWidth) - parseFloat(cs0.borderRightWidth)); }
  out.condition = document.getElementById('example-bars') ? 'C' : (document.getElementById('text-input') ? 'T' : 'S');
  // the 20th poster's card at the top of the page (rebuild 2026-11-28: a list of 20 in view in S and T at 1440x900)
  window.scrollTo({top: 0, behavior: 'instant'});
  const all = Array.from(document.querySelectorAll('.recommendations-scroll .rec-card'));
  out.n_cards = all.length;
  if (all.length) { const r = all[all.length - 1].getBoundingClientRect(); out.last_card_bottom = Math.round(r.bottom); }
  if (all.length) {  // columns of the list: cards on the first row; rows full when it divides the count (2026-12-01)
    const t0 = Math.round(all[0].getBoundingClientRect().top + scrollY);
    out.per_row = all.filter(c => Math.abs(Math.round(c.getBoundingClientRect().top + scrollY) - t0) < 4).length;
    const w0 = all[0].getBoundingClientRect().width;
    out.card_w = Math.round(w0);
    const t = all.find(c => c.querySelector('.rec-title')), g = all.find(c => c.querySelector('.rec-genres'));
    out.card_parts = !!(t && g);
    out.mark_clipped = Array.from(document.querySelectorAll('.recommendations-scroll .mark-btn')).filter(b => b.scrollWidth > b.clientWidth + 1).length;
    out.mark_count = document.querySelectorAll('.recommendations-scroll .mark-btn').length;
    const rt = (t || all[0]).querySelector('.rec-title'), rg = (g || all[0]).querySelector('.rec-genres'), rc = (t || all[0]).getBoundingClientRect();
    // console card (2026-12-02): .rec-title is display:contents, so it has no box of its own; its text is measured with a Range
    const boxOf = e => { if (getComputedStyle(e).display !== 'contents') return e.getBoundingClientRect();
      const rg2 = document.createRange(); rg2.selectNodeContents(e); return rg2.getBoundingClientRect(); };
    if (rt && rg) { const a = boxOf(rt), b = boxOf(rg);
      out.title_inside_card = a.left >= rc.left && a.right <= rc.right + 0.5 && b.bottom <= rc.bottom + 0.5; }
  }
  const card = document.querySelector('.recommendations-scroll .rec-card');
  if (card) {
    card.scrollIntoView({block: 'center', behavior: 'instant'});
    const r = card.getBoundingClientRect();
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 3);
    out.card = {w: Math.round(r.width), h: Math.round(r.height), hit: !!hit && card.contains(hit)};
  }
  const btn = document.getElementById('apply-btn');
  const panel0 = document.getElementById('steering-panel');
  const area = document.getElementById('steering-lock-target');
  const col = document.querySelector('.control-column');
  const sect = document.querySelector('.recommendations-section');
  out.apply_shown = vis(btn);
  out.at = {};
  for (const [name, y] of [['top', 0], ['end', document.documentElement.scrollHeight]]) {
    go(y);
    const a = {};
    if (out.apply_shown) { const r = btn.getBoundingClientRect();
      a.apply = {top: Math.round(r.top), bottom: Math.round(r.bottom),
                 inside: r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth}; }
    if (vis(area)) { const r = area.getBoundingClientRect();
      a.control_px = Math.round(Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0))); }
    if (col && sect) {
      const s = sect.getBoundingClientRect();
      const hits = [];
      const others = Array.from(col.querySelectorAll('*')).filter(vis)
        .concat(Array.from(document.querySelectorAll('.toast-msg')).filter(vis));
      others.forEach(e => { const r = e.getBoundingClientRect();
        const ox = Math.min(r.right, s.right) - Math.max(r.left, s.left);
        const oy = Math.min(r.bottom, s.bottom) - Math.max(r.top, s.top);
        if (ox > 1 && oy > 1) hits.push((e.id || e.className || e.tagName).toString().slice(0, 40)); });
      a.overlaps = hits.slice(0, 5);
    }
    out.at[name] = a;
  }
  go(0);
  // S: every concept the strip lists as acting has a slider on screen with its value (reachable, can go back to 0)
  const chips = Array.from(document.querySelectorAll('#list-basis .basis-chip')).filter(vis)
    .map(c => c.textContent.replace(/^[\u25B2\u25BC]\s*/, '').trim());
  if (document.getElementById('sliders-container') && chips.length) {
    const cards = Array.from(document.querySelectorAll('#sliders-container .slider-card')).map(c => ({
      label: (c.querySelector('.slider-label')?.textContent || '').trim(),
      value: (c.querySelector('.slider-value')?.textContent || '').trim()}));
    out.strip_chips = chips;
    out.strip_unreachable = chips.filter(l => !cards.some(c => c.label === l && c.value !== '0.00'));
  }
  // S after step 1: complete slider cards in view with the control area at its top (no search results and no search
  // message: a search outcome takes the top of the control area by design)
  const sliders = document.getElementById('sliders-container');
  const results = document.getElementById('feature-search-results');
  const searchStatus = document.getElementById('feature-search-status');
  if (sliders && area && panel0 && !panel0.classList.contains('locked') && !(results && results.children.length)
      && !(searchStatus && searchStatus.textContent.trim()) && !sliders.querySelector('.moved-slider-header')) {
    const keep = area.scrollTop; area.scrollTop = 0;
    const ar = area.getBoundingClientRect();
    const top = Math.max(ar.top, 0), bottom = Math.min(ar.bottom, innerHeight);
    const cards = Array.from(sliders.querySelectorAll('.slider-card')).map(c => c.getBoundingClientRect());
    out.cards_visible = cards.filter(r => r.height > 0 && r.top >= top - 0.5 && r.bottom <= bottom + 0.5).length;
    out.card_heights = cards.slice(0, 4).map(r => Math.round(r.height));
    area.scrollTop = keep;
  }
  // the locked step 2: contrast of its text with every ancestor's opacity applied
  const parse = c => { const m = c.match(/rgba?\(([^)]+)\)/); if (!m) return null;
    const p = m[1].split(',').map(s => parseFloat(s)); return {r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1}; };
  const lum = c => { const f = v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b); };
  const bgOf = el => { let e = el; while (e) { const c = parse(getComputedStyle(e).backgroundColor);
      if (c && c.a > 0.5) return c; e = e.parentElement; } return {r: 255, g: 255, b: 255, a: 1}; };
  const panel = document.getElementById('steering-panel');
  out.locked = !!panel && panel.classList.contains('locked') && vis(panel);
  if (out.locked) {
    const low = [];
    // 2026-12-01: the locked control is dimmed on purpose (panel class awaiting-selection, opacity 0.6); the head, the
    // hint line and the state line keep 4.5:1, the dimmed control's own text 2:1 (a disabled control; it stays legible)
    const dimmed = panel.classList.contains('awaiting-selection');
    panel.querySelectorAll('.lock-hint, .steering-header h3, .steering-instructions, #control-state, .slider-label, '
      + '.slider-description-snippet, .text-steering-label, .text-steering-hint, .text-steering-example, '
      + '#example-marks-count').forEach(el => {
      if (!vis(el) || !(el.innerText || '').trim()) return;
      const limit = dimmed && el.closest('#steering-lock-target') ? 2 : 4.5;
      const fg = parse(getComputedStyle(el).color); const bg = bgOf(el);
      let alpha = fg.a; for (let e = el; e && e !== document.body; e = e.parentElement) alpha *= parseFloat(getComputedStyle(e).opacity);
      const mix = k => fg[k] * alpha + bg[k] * (1 - alpha);
      const a = lum({r: mix('r'), g: mix('g'), b: mix('b')}), b = lum(bg);
      const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
      if (ratio < limit) low.push({sel: (el.id || el.className).toString().slice(0, 40), ratio: Math.round(ratio * 100) / 100});
    });
    out.locked_low_contrast = low;
  }
  return out;
}"""

# filled-blue (primary) buttons visible in the window: one per screen at any moment (rebuild 2026-11-28); a disabled
# Get Recommendations is drawn as a plain button and does not count
PRIMARY_JS = r"""() => { const norm = c => { const d = document.createElement('i'); d.style.color = c; document.body.appendChild(d);
    const v = getComputedStyle(d).color.replace(/\s/g, ''); d.remove(); return v; };
  // the app's blue (other pages) and, on the steering page, the console's own accent token --sk-accent (light and dark skin)
  const fills = ['rgb(29,78,216)'], tok = getComputedStyle(document.body).getPropertyValue('--sk-accent').trim();
  if (tok) fills.push(norm(tok));
  return Array.from(document.querySelectorAll('button, a, [role=button], input[type=submit]')).filter(e => {
  const cs = getComputedStyle(e); if (cs.display === 'none' || cs.visibility === 'hidden') return false;
  const r = e.getBoundingClientRect(); if (r.width < 1 || r.height < 1 || r.bottom < 0 || r.top > innerHeight) return false;
  if (e.closest('[aria-hidden="true"], .resolution-overlay:not(.show), .loading-overlay.hidden')) return false;
  return fills.includes(cs.backgroundColor.replace(/\s/g, '')); }).map(e => (e.id || e.textContent || '').trim().slice(0, 40)); }"""

RANK_JS = r"""() => Array.from(document.querySelectorAll('label.ranking-cell')).map(l => {
  const r = l.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)]; })"""


def check_elicitation_footer(w, stem):
    """The elicitation's sticky footer: opaque, and at the end of the page nothing of the gallery is under it (a
    window shot scrolled to the end is saved as <NN>_<stem>_end_<W>x<H>.png)."""
    page = w.page
    for size in ((1440, 900), (1280, 800)):
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.evaluate("() => window.scrollTo({top: document.documentElement.scrollHeight, behavior: 'instant'})")
        page.wait_for_timeout(300)
        m = page.evaluate(r"""() => { const bar = document.querySelector('.actions-card'); if (!bar) return null;
            const b = bar.getBoundingClientRect(); const cs = getComputedStyle(bar);
            const under = Array.from(document.querySelectorAll('.movie-card, button[name=load_more], .gallery-card'))
                .filter(e => { const r = e.getBoundingClientRect();
                    return Math.min(r.bottom, b.bottom) - Math.max(r.top, b.top) > 1
                        && Math.min(r.right, b.right) - Math.max(r.left, b.left) > 1; })
                .map(e => (e.className || e.tagName).toString().slice(0, 30));
            const a = (cs.backgroundColor.match(/rgba?\(([^)]+)\)/) || [, '0,0,0,0'])[1].split(',');
            return {under: under.slice(0, 4), alpha: a.length > 3 ? parseFloat(a[3]) : 1,
                    blur: cs.backdropFilter || 'none'}; }""")
        page.screenshot(path=str(w.out / ("%02d_%s_end_%dx%d.png" % (w.n, stem, size[0], size[1]))))
        where = "%s_end_%dx%d" % (stem, size[0], size[1])
        record("elicitation: nothing of the gallery under the footer at the page end", where,
               m is not None and not m["under"], str(m))
        record("elicitation: the footer is opaque", where, m is not None and m["alpha"] == 1 and m["blur"] == "none",
               str(m))
    page.set_viewport_size({"width": 1440, "height": 900})
    page.evaluate("() => window.scrollTo({top: 0, behavior: 'instant'})")


def record(what, where, ok, detail=""):
    CHECKS.append({"what": what, "where": where, "ok": bool(ok), "detail": detail})


def check_frame(page, where, size):
    """The regression checks of the steering page at one window size (CHECK mode)."""
    m = page.evaluate(FRAME_JS)
    w, h = size
    if m.get("note") and not m.get("final_locked"):  # after the last selection the cards are locked on purpose
        lw, cw = (m.get("list") or {}).get("w", 0), (m.get("column") or {}).get("inner_w", 0)
        record("the list spans its column with the no-change note", where, lw >= 600 and lw >= cw - 2,
               "list %s px of %s" % (lw, cw))
        record("first card takes a click with the no-change note", where, (m.get("card") or {}).get("hit"),
               str(m.get("card")))
    if w >= 1280:
        for at, a in m["at"].items():
            if m["apply_shown"] and (w, h) in ((1440, 900), (1280, 800), (1366, 768)) + LOW_WINDOWS:
                record("Get Recommendations inside the viewport (%s)" % at, where, a.get("apply", {}).get("inside"),
                       str(a.get("apply")))
                record("control area shows >= 100 px (%s)" % at, where, a.get("control_px", 0) >= 100,
                       "%s px" % a.get("control_px"))
            record("nothing of the right column overlaps the list (%s)" % at, where, not a.get("overlaps"),
                   ", ".join(a.get("overlaps") or []))
    if m.get("n_cards") and "per_row" in m and w >= 1100 and not m.get("final_locked"):
        n, per = m["n_cards"], m["per_row"]
        want = 10 if n == 20 else per   # console page (2026-12-02): two rows of ten at every window of the study
        record("list rows are full (columns divide the number of movies)", where, n % per == 0,
               "%d movies, %d a row" % (n, per))
        if n == 20:
            record("20 movies: 10 a row at every window", where, per == want, "%d a row at %d px" % (per, w))
        if m.get("mark_count"):
            record("C: the More / Less like this labels are not clipped", where, m.get("mark_clipped") == 0,
                   "%s of %s clipped, card %s px wide" % (m.get("mark_clipped"), m.get("mark_count"), m.get("card_w")))
        record("card = poster + title + genres line inside one card box", where,
               m.get("card_parts") and m.get("title_inside_card"), "parts %s, inside %s" % (m.get("card_parts"), m.get("title_inside_card")))
    if (w, h) == (1440, 900) and m.get("condition") in ("S", "T", "C") and m.get("n_cards") == 20:
        record("all 20 posters in the 1440x900 window without scrolling (S, T, C)", where,
               m.get("last_card_bottom", 10 ** 6) <= h, "20th card bottom %s px, window %d" % (m.get("last_card_bottom"), h))
    if m.get("locked"):
        record("locked step 2 text >= 4.5:1 (the dimmed control's text >= 2:1)", where, not m.get("locked_low_contrast"), str(m.get("locked_low_contrast")))
    if "cards_visible" in m and (w, h) in MIN_SLIDER_CARDS:
        record("S: >= %d complete slider cards in view after step 1" % MIN_SLIDER_CARDS[(w, h)], where,
               m["cards_visible"] >= MIN_SLIDER_CARDS[(w, h)],
               "%d cards, heights %s" % (m["cards_visible"], m.get("card_heights")))
        CARD_COUNTS.setdefault("%dx%d" % (w, h), []).append((where, m["cards_visible"]))
    if "strip_unreachable" in m:
        record("every slider the strip lists is on screen with its value", where, not m["strip_unreachable"],
               "%s of %s" % (m["strip_unreachable"], m.get("strip_chips")))
    return m


# ---- the app, in-process, with the stubbed recommender made realistic ---------------------------------

def fix_block_order(order: str, config_path: Path):
    """QA only: give the walk's participants a fixed block order (model ids, e.g. "s,c,t", the order of the phase-1
    shots), so the shot names (S1, C2, T3) can be compared run by run. The app's counterbalancing is replaced here
    only; the labels stay random per participant as in the app."""
    from server.plugins.steering.service import participation

    ids = [m.get("id") for m in json.loads(config_path.read_text(encoding="utf-8"))["models"]]
    wanted = [ids.index(x.strip()) for x in order.split(",")]
    participation.order_for_slot = lambda k, seed, slot: list(wanted) if k == len(wanted) else list(range(k))


def build_app(work: Path, config_path: Path):
    os.environ["DATABASE_URL"] = "sqlite:///%s" % (work / "ui.sqlite")
    os.environ["SESSION_DATABASE_URL"] = "sqlite:///%s" % (work / "ui_sessions.sqlite")
    os.environ["EVENT_OUTBOX_PATH"] = str(work / "outbox" / "events.jsonl")
    os.environ.setdefault("APP_SECRET_KEY", "ui-inprocess")
    os.environ["BACKUP_INTERVAL_MINUTES"] = "0"
    os.environ["EASYSTUDY_ALLOW_SIGNUP"] = "1"  # the walk signs up its QA account (also in a --work database that has one)
    (work / "outbox").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(QA))
    import simulate_study as sim

    sim.install_fakes()
    from server.platform.app import create_app
    from server.plugins.steering.recommendation import semantic_registry
    from server.plugins.utils import data_loading

    real_load = data_loading.load_ml_dataset
    real_clusters = semantic_registry.load_semantic_clusters
    app = create_app()
    sim.patch_fakes()
    realistic(app, real_load, real_clusters)
    return app


def realistic(app, real_load, real_clusters):
    import numpy as np

    from server.plugins.steering.modalities import examples
    from server.plugins.steering.modalities.base import SteeringResult
    from server.plugins.steering.recommendation import example_step, text_bridge
    from server.plugins.steering.recommendation.features import get_sae_features
    from server.plugins.steering.routes.steering import actions
    from server.plugins.steering.service import audit
    from server.plugins.steering.service import iteration_controller as ic
    from server.plugins.steering.service import session_controller as sc
    from server.plugins.steering.study_config import slider_pool_of

    loader = real_load("ml-32m-filtered")
    img_dir = REPO / "server" / "static" / "datasets" / "ml-32m-filtered" / "img"
    loader.img_dir_path = str(img_dir)
    load = lambda *a, **kw: loader  # noqa: E731
    # the elicitation imports the loader under a second module name ("data_loading" on sys.path): one loader for all
    import server.plugins.utils.preference_elicitation  # noqa: F401
    for mod in list(sys.modules.values()):
        if getattr(mod, "load_ml_dataset", None) is not None and mod.__name__ != __name__:
            mod.load_ml_dataset = load
    audit.load_ml_dataset = load
    ic.load_ml_dataset = load
    sc.load_semantic_clusters = real_clusters

    # popular movies with a poster, in a fixed shuffled order; each list takes the next 20 (never repeats)
    counts = loader.ratings_df.groupby("movieId").size().sort_values(ascending=False)
    with_img = {int(p.stem) for p in img_dir.glob("*.jpg") if p.stem.isdigit()}
    popular = [int(m) for m in counts.index if int(m) in with_img][:2500]
    random.Random(7).shuffle(popular)
    cursor = {"i": 20}   # the first 20 are the starting list of every block (first_list below)

    def recs(loader_=None, selected_movies=(), feature_adjustments=None, model_config=None, k=20, **kw):
        taken = {int(m) for m in selected_movies or ()}
        out = []
        while len(out) < k:
            mid = popular[cursor["i"] % len(popular)]
            cursor["i"] += 1
            if mid in taken:
                continue
            taken.add(mid)
            row = loader.movies_df_indexed.loc[mid]
            idx = loader.movie_id_to_index[mid]
            genres = [g for g in str(row.genres).split("|") if g != "(no genres listed)"]
            out.append({"title": row.title, "movie_idx": mid, "movie_id": mid, "score": 0.5,
                        "metadata": " | ".join(genres), "matched_features": {},
                        "model": (model_config or {}).get("id", "unknown"), "url": loader.get_image(idx),
                        "overview": loader.get_plot(idx)})
        return {"recommendations": out, "debug": {}}

    def first_list(loader_=None, selected_movies=(), feature_adjustments=None, model_config=None, k=20, **kw):
        # what the page builds when it opens: the best movies not yet shown in the block. At the start of a block
        # nothing is shown, so every block opens with the same list (the real app: the list of the liked movies alone)
        saved = cursor["i"]
        cursor["i"] = 0
        try:
            return recs(loader_, selected_movies, feature_adjustments, model_config, k, **kw)
        finally:
            cursor["i"] = saved

    sc.generate_steered_recommendations_for_model = first_list
    sc.generate_steered_recommendations = lambda *a, **kw: first_list(*a, **kw)["recommendations"]
    ic.generate_steered_recommendations_for_model = recs
    ic.generate_steered_recommendations = lambda *a, **kw: recs(*a, **kw)["recommendations"]

    def first_screen(selected_movies=None, conf=None, active_model_cfg=None, num_sliders=16):
        pool = slider_pool_of(conf, active_model_cfg)
        return get_sae_features(top_k=num_sliders, model_id=(active_model_cfg or {}).get("sae"), pool=pool)

    sc.select_slider_features = first_screen

    clusters = real_clusters()["clusters"]
    stop = set("a an the of and or for with more less no not fewer without please some bit very much movies movie "
               "films film like want lot".split())

    def words(text):
        return [w for w in re.findall(r"[a-z]+", str(text).lower()) if w not in stop and len(w) > 2]

    class Text:  # a stand-in for the text bridge: real labels, picked by word overlap with each clause
        def apply(self, data, conf=None, active_model=None):
            query = str(data.get("query", ""))
            shown = {}
            matched = 0
            # the block's clauses with their counts (the page's accumulating requests), or one request's clauses
            if data.get("text_clauses") is not None:
                parts = [(words(e["query"]), float(e["sign"]), int(e.get("count", 1))) for e in data["text_clauses"]]
            else:
                parts = [(words(clause), -1.0 if re.search(r"\b(less|no|fewer|without|not|avoid)\b", clause) else 1.0, 1)
                         for clause in re.split(r",|;|\bbut\b|\band\b", query.lower())]
            for ws, sign, count in parts:
                if not ws:
                    continue
                matched += 1
                scored = []
                for c in clusters:
                    hay = " ".join(words(c.get("label", "") + " " + c.get("description", "")))
                    score = sum(2 if w in c.get("label", "").lower() else 1 for w in ws if w[:5] in hay)
                    if score:
                        scored.append((score, c["label"]))
                scored.sort(key=lambda t: -t[0])
                for rank, (_, label) in enumerate(scored[:3]):
                    shown[label] = shown.get(label, 0.0) + count * sign * (1.0, 0.55, 0.3)[rank]
            shown = {k: v for k, v in shown.items() if abs(v) > 1e-9}
            top = sorted(shown.items(), key=lambda kv: -abs(kv[1]))[:5]
            meta = {"matched": matched if top else 0, "segments": [], "method": "text-bridge",
                    "text_evidence": "text-bridge", "display_only": True, "display_adjustments": {},
                    "text_bridge_shown": [{"label": lab, "coef": round(v, 3), "atom_id": lab} for lab, v in top],
                    "text_bridge": {"form": "kernel", "fake": True}}
            return SteeringResult(features=[], adjustments={}, metadata=meta)

    actions.get_modality_strategy = lambda name: Text()

    ids = [int(m) for m in loader.movies_df_indexed.index]
    rng = np.random.default_rng(11)
    items = rng.normal(size=(len(ids), 16))
    items /= np.linalg.norm(items, axis=1, keepdims=True)
    labels = [c["label"] for c in clusters if c.get("label")][:400]
    atoms = rng.normal(size=(len(labels), 16))
    art = types.SimpleNamespace(atoms=atoms / np.linalg.norm(atoms, axis=1, keepdims=True), atom_kind="decoder",
                                atom_ids=np.array(["unit_%d" % j for j in range(len(labels))]),
                                atom_labels=np.array(labels))
    index_of = {m: i for i, m in enumerate(ids)}
    centre = items.mean(axis=0)

    def click_step(rounds, conf=None, active_model=None):
        out = example_step.block_step(rounds, items, index_of, centre, art, active_model.get("example_step") or {},
                                      0.264525)
        out.update(shown=text_bridge.top_shown(out["code"], 5), atom_kind="fake-decoder", beta=2.15)
        return out

    examples.compute_example_step = click_step


def create_study(app, config_path: Path):
    from server.platform.persistence.base_models import User, UserStudy
    from server.platform.persistence.db import db

    conf = json.loads(config_path.read_text(encoding="utf-8"))
    app.config["WTF_CSRF_ENABLED"] = False
    with app.app_context():
        db.create_all()
        db.session.add(User(email="ui-admin@example.org", password="x", authenticated=True, admin=True))
        db.session.commit()
        admin = app.test_client()
        with admin.session_transaction() as s:
            s["_user_id"] = "ui-admin@example.org"
            s["_fresh"] = True
        r = admin.post("/create-user-study", data=json.dumps({"parent_plugin": "sae_steering", "config": conf}),
                       content_type="application/json")
        study = UserStudy.query.order_by(UserStudy.id.desc()).first()
        if study is None:
            raise SystemExit("create-user-study failed: %s %s" % (r.status_code, r.get_data(as_text=True)[:300]))
        study.initialized, study.active = True, True
        db.session.commit()
        guid = study.guid
    app.config["WTF_CSRF_ENABLED"] = True  # the participant's pages post their real CSRF tokens
    return guid, conf


class InProcess:
    """page.route handler: http://app.local/... -> the Flask app via one test client (its own cookie jar).

    ``redirects``: how a page navigation that the app answers with a redirect reaches its target (Chromium does not
    route the target of a fulfilled 3xx). "page" (this script's walk): a one-line page replaces itself with the
    target. "state" (qa/walkthrough.py --inprocess): the redirects are followed here and the target page is served
    with a first script that sets the address to the target (history.replaceState), so page.url, wait_for_url and the
    page's own location.pathname end on the target in one navigation, as with a real server. A fetch always gets the
    target's answer."""

    def __init__(self, app, log, redirects="page"):
        self.client = app.test_client()
        self.log = log
        self.count = 0
        self.redirects = redirects

    def follow(self, resp, url):
        """Follow the app's redirects in-process (GET): (final response, final url)."""
        hops = 0
        while 300 <= resp.status_code < 400 and resp.headers.get("Location") and hops < 8:
            target = urljoin(url, resp.headers["Location"].replace("http://localhost", ORIGIN))
            if urlparse(target).netloc != urlparse(ORIGIN).netloc:
                break  # a redirect out of the app is left to the browser
            resp.close()
            t = urlparse(target)
            resp = self.client.open(t.path, method="GET", query_string=t.query, base_url=ORIGIN,
                                    follow_redirects=False)
            url = target
            hops += 1
        return resp, url

    def __call__(self, route):
        req = route.request
        url = urlparse(req.url)
        headers = {k: v for k, v in req.headers.items()
                   if k.lower() not in ("cookie", "host", "content-length", "accept-encoding")}
        body = req.post_data_buffer
        try:
            resp = self.client.open(url.path, method=req.method, query_string=url.query, headers=headers,
                                    data=body, base_url=ORIGIN, follow_redirects=False)
            redirected = 300 <= resp.status_code < 400 and resp.headers.get("Location")
            if redirected and req.resource_type == "document" and self.redirects == "page":
                # a one-line page that replaces itself with the target (the address bar ends on the target)
                target = resp.headers["Location"].replace("http://localhost", ORIGIN)
                resp.close()
                self.count += 1
                route.fulfill(status=200, headers={"content-type": "text/html; charset=utf-8"},
                              body="<!doctype html><meta charset='utf-8'><script>location.replace(%s)</script>"
                              % json.dumps(target))
                return
            resp, final = self.follow(resp, req.url)
            data = resp.get_data()
            if (redirected and final != req.url and req.resource_type == "document"
                    and "html" in (resp.headers.get("Content-Type") or "")):
                data = with_address(data, final)
            out = {}
            for k, v in resp.headers.items():
                if k.lower() in ("set-cookie", "content-length", "transfer-encoding"):
                    continue
                out[k] = v
            status = resp.status_code
            resp.close()
        except Exception as exc:  # an app error becomes a 599 the log shows
            self.log.append({"url": req.url, "error": "%s: %s" % (type(exc).__name__, exc)})
            data, out, status = str(exc).encode(), {"content-type": "text/plain"}, 599
        self.count += 1
        if status >= 400:
            self.log.append({"url": req.url, "method": req.method, "status": status})
        route.fulfill(status=status, headers=out, body=data)


def with_address(html: bytes, url: str) -> bytes:
    """The page's first script sets the address bar to ``url`` (same origin, no navigation)."""
    script = ("<script>history.replaceState(history.state, '', %s)</script>" % json.dumps(url)).encode()
    m = re.search(rb"<head[^>]*>", html, re.I)
    at = m.end() if m else 0
    return html[:at] + script + html[at:]


class InProcessResponse:
    """The part of Playwright's APIResponse that qa/walkthrough.py reads."""

    def __init__(self, status, url, body, headers):
        self.status, self.url, self._body, self.headers = status, url, body, headers
        self.ok = 200 <= status < 300

    def body(self):
        return self._body

    def text(self):
        return self._body.decode("utf-8", "replace")

    def json(self):
        return json.loads(self._body.decode("utf-8"))


class InProcessRequest:
    """A stand-in for ``page.request`` (Playwright's APIRequestContext does not go through page routes): the same
    get/post calls, answered by the in-process client of the page's browser context, so they share its cookies (the
    admin session, the CSRF token of the page). Redirects are followed as Playwright does; ``url`` is the final one."""

    def __init__(self, handler: InProcess):
        self.handler = handler

    def _call(self, method, url, form=None, data=None, headers=None):
        u = urlparse(urljoin(ORIGIN + "/", url))
        resp = self.handler.client.open(u.path, method=method, query_string=u.query, data=form if form is not None
                                        else data, headers=headers or {}, base_url=ORIGIN, follow_redirects=False)
        resp, final = self.handler.follow(resp, u.geturl())
        out = InProcessResponse(resp.status_code, final, resp.get_data(), dict(resp.headers))
        resp.close()
        return out

    def get(self, url, timeout=None, **_):
        return self._call("GET", url)

    def post(self, url, form=None, data=None, headers=None, timeout=None, **_):
        return self._call("POST", url, form=form, data=data, headers=headers)


# ---- the walk -----------------------------------------------------------------------------------------

class Walk:
    def __init__(self, page, out: Path, metrics: dict):
        self.page, self.out, self.metrics = page, out, metrics
        self.n = 0
        self.shots = []

    def settle(self, ms=500):
        try:
            self.page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass
        self.page.wait_for_timeout(ms)

    def shoot(self, name, widths=WIDE, gate=False, viewport_only=False, keep_mouse=False, prep=None):
        """Full-page shots at each width (the resolution gate hidden unless gate=True) and the DOM once."""
        self.n += 1
        stem = "%02d_%s" % (self.n, name)
        page = self.page
        if not keep_mouse:
            page.mouse.move(0, 0)
        (self.out / (stem + ".html")).write_text(page.content(), encoding="utf-8")
        rec = {"stem": stem, "url": urlparse(page.url).path, "widths": {}}
        steering = page.locator("#steering-panel").count() > 0
        for spec in widths:
            # an int is a width at its usual height; a (width, height) pair is an explicit window (file _WxH)
            w, h = spec if isinstance(spec, tuple) else (spec, HEIGHTS.get(spec, 900))
            suffix = "%dx%d" % (w, h) if isinstance(spec, tuple) else "%d" % w
            page.set_viewport_size({"width": w, "height": h})
            page.wait_for_timeout(350)
            if prep:  # what the page itself does at this window size (e.g. T brings its bars into view)
                page.evaluate(prep)
                page.wait_for_timeout(100)
            shown = page.evaluate("() => !!document.querySelector('#resolutionOverlay.show')")
            page.evaluate("""hide => { let s = document.getElementById('qa-hide-gate'); if (s) s.remove();
                if (!hide) return; s = document.createElement('style'); s.id = 'qa-hide-gate';
                s.textContent = '#resolutionOverlay{display:none !important}'; document.head.appendChild(s); }""",
                          bool(shown and not gate))
            path = self.out / ("%s_%s.png" % (stem, suffix))
            # full page as in phase 1 (the sticky right column is drawn once, at the top, at the window's height);
            # the steering page at 1366x768 and at the low windows: only the window, as the participant sees it
            page.evaluate("() => window.scrollTo({top: 0, behavior: 'instant'})")
            window_only = viewport_only or (steering and (isinstance(spec, tuple) or w == LAPTOP))
            page.screenshot(path=str(path), full_page=not window_only, animations="disabled")
            m = page.evaluate(METRICS_JS)
            m["gate_shown"] = shown
            if CHECK["on"] and not gate and not shown:
                primaries = page.evaluate(PRIMARY_JS)
                record("at most one primary (filled blue) button on screen", "%s_%s" % (stem, suffix),
                       len(primaries) <= 1, str(primaries))
            if CHECK["on"] and steering and not gate:
                tok = page.evaluate("() => getComputedStyle(document.body).getPropertyValue('--sk-accent').trim()")
                record("steering page: the console's accent token resolves (the primary-button check is not vacuous)",
                       "%s_%s" % (stem, suffix), bool(tok), tok)
                m["frame"] = check_frame(page, "%s_%s" % (stem, suffix), (w, h))
            rec["widths"][suffix] = m
            page.evaluate("() => { const s = document.getElementById('qa-hide-gate'); if (s) s.remove(); }")
        page.set_viewport_size({"width": 1440, "height": 900})
        page.wait_for_timeout(200)
        self.shots.append(rec)
        print("[ui] %s %s" % (stem, rec["url"]), flush=True)
        return stem

    def tab_order(self, key, presses=45):
        page = self.page
        page.evaluate("() => { document.activeElement && document.activeElement.blur(); window.scrollTo(0, 0); }")
        page.mouse.click(5, 5)
        seq = []
        for _ in range(presses):
            page.keyboard.press("Tab")
            seq.append(page.evaluate(TAB_ORDER_JS))
        self.metrics.setdefault("tab_order", {})[key] = seq
        # the Tab presses scrolled the control area to the focused slider: back to the top, as a participant finds it
        page.evaluate("() => { document.activeElement && document.activeElement.blur(); window.scrollTo(0, 0);"
                      " const a = document.getElementById('steering-lock-target'); if (a) a.scrollTop = 0; }")

    def contrast(self, key):
        self.metrics.setdefault("contrast", {})[key] = self.page.evaluate(CONTRAST_JS, CONTRAST_SELECTORS)


def arrive(page):
    """Wait for the real page after a navigation (a redirect first shows a one-line page with an empty body)."""
    page.wait_for_function("() => document.readyState === 'complete' && document.body"
                           " && document.body.innerText.trim().length > 0", timeout=60000)


def condition_of(page):
    if page.locator("#example-bars").count():
        return "C"
    if page.locator("#text-input").count():
        return "T"
    return "S"


def approve(page):
    with page.expect_response(lambda r: "/approve-preferences" in r.url):
        page.click("#approve-preferences-btn")
    page.wait_for_timeout(400)


PROBLEMS = []  # things a participant could not do with the mouse (the walk then dispatches the click)


def select_cards(page, n):
    for _ in range(n):
        card = page.locator(".recommendations-scroll .rec-card:not(.selected)").first
        try:
            card.click(timeout=4000)
        except Exception:
            PROBLEMS.append({"url": urlparse(page.url).path, "what": "a movie card could not be clicked with the mouse",
                             "iteration": page.inner_text("#iteration-badge").strip()})
            card.dispatch_event("click")
        page.wait_for_timeout(120)


def get_recommendations(page):
    with page.expect_response(lambda r: "/adjust-features" in r.url, timeout=60000) as info:
        page.click("#apply-btn")
    page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=60000)
    page.wait_for_timeout(600)
    try:
        return info.value.json()
    except Exception:
        return {}


def block(w: Walk, pos: int):
    page = w.page
    page.wait_for_selector(".rec-card", timeout=60000)
    w.settle()
    c = condition_of(page)
    tag = "%s%d" % (c, pos + 1)
    label = page.inner_text(".page-header h1").strip()
    w.metrics.setdefault("blocks", []).append({"pos": pos + 1, "condition": c, "label": label})
    w.shoot("%s_it1_initial" % tag, widths=STEER + (NARROW,) + WINDOWS)
    if pos == 0:
        w.shoot("%s_it1_initial_768_gate" % tag, widths=(NARROW,), gate=True, viewport_only=True)
    # round 1 shows the starting list (2026-12-01): no selection step, the panel open from the start, no poster to select
    m = page.evaluate("""() => ({title: document.getElementById('approval-title').innerText.trim(),
        button: !!document.getElementById('approve-preferences-btn')?.offsetParent,
        locked: document.getElementById('steering-panel').classList.contains('locked'),
        step2: !!document.getElementById('step2-label')?.offsetParent,
        apply: !document.getElementById('apply-btn').disabled,
        copy: document.getElementById('approval-copy').innerText.trim()})""")
    record("round 1: the starting list, no selection button, panel open, Get Recommendations enabled", tag + "_it1",
           m["title"].startswith("Starting list") and not m["button"] and not m["locked"] and not m["step2"] and m["apply"]
           and "controls below" in m["copy"], str(m))   # console (2026-12-02): the controls are under the list
    page.locator(".recommendations-scroll .rec-card").first.click()
    record("round 1: a click on a poster selects nothing", tag + "_it1",
           not page.locator(".recommendations-scroll .rec-card.selected").count(), "")
    w.tab_order(c + "_round1")
    # hover on a poster (the plot shows on hover), viewport only
    page.set_viewport_size({"width": 1440, "height": 900})
    page.evaluate("() => window.scrollTo(0, 0)")
    page.locator(".recommendations-scroll .rec-card").nth(1).hover()
    page.wait_for_timeout(400)
    w.shoot("%s_it1_hover" % tag, widths=(1440,), viewport_only=True, keep_mouse=True)
    if pos == 0:  # the loading state: the page's own overlay, shown as Get Recommendations shows it
        page.evaluate("() => document.getElementById('loading-overlay').classList.remove('hidden')")
        w.shoot("%s_it1_loading" % tag, widths=(1440,), viewport_only=True)
        page.evaluate("() => document.getElementById('loading-overlay').classList.add('hidden')")

    if c == "S":
        sliders = page.locator("#sliders-container input.slider-control")
        for idx, key, presses in ((0, "ArrowRight", 12), (1, "ArrowLeft", 8)):   # as the mockup (steer_s)
            s = sliders.nth(idx)
            s.scroll_into_view_if_needed()
            s.focus()
            for _ in range(presses):
                s.press(key)
            page.wait_for_timeout(150)
        w.shoot("%s_it1_keyboard_focus_on_slider" % tag, widths=(1440,), viewport_only=True, keep_mouse=True)
        page.evaluate("() => document.activeElement && document.activeElement.blur()")   # as the mockup: nothing focused
        w.shoot("%s_it1_two_sliders_moved" % tag, widths=STEER + (NARROW,) + WINDOWS)
        page.fill("#feature-search-input", "war")
        page.click("#feature-search-btn")
        page.wait_for_timeout(400)
        w.shoot("%s_it1_search_war" % tag, widths=STEER)
        page.fill("#feature-search-input", "zzzq")
        page.click("#feature-search-btn")
        page.wait_for_timeout(300)
        w.shoot("%s_it1_search_no_match" % tag, widths=(1440,))
        page.fill("#feature-search-input", "war")
        page.click("#feature-search-btn")
        page.wait_for_timeout(300)
        # move one search result that is not on the slider list: after the new list it must stay reachable
        # (without the history panel it is kept at the top of the slider list)
        found = page.locator("#feature-search-results input.slider-control")
        for i in range(found.count()):
            fid = found.nth(i).get_attribute("data-search-feature-id")
            if fid and not page.locator("#slider-card-%s" % fid).count():
                found.nth(i).focus()
                for _ in range(6):
                    found.nth(i).press("ArrowRight")
                w.metrics["search_moved"] = fid
                break
        page.wait_for_timeout(150)
    elif c == "T":
        page.fill("#text-input", TEXT_REQUEST)
        if not w.metrics.get("text_reading_shot"):  # 2026-12-01: the "reading" state, the answer held back for the shot
            w.metrics["text_reading_shot"] = True
            held = []
            page.route("**/parse-text-steering*", lambda route: held.append(route))
            page.click("#parse-text-btn")
            page.wait_for_selector("#text-reading.show", timeout=5000)
            m = page.evaluate("""() => ({box: document.getElementById('text-input').disabled,
                btn: document.getElementById('parse-text-btn').disabled, apply: document.getElementById('apply-btn').disabled,
                line: document.getElementById('text-reading').innerText.trim()})""")
            record("text reading: line shown, box, button and Get Recommendations disabled", tag + "_reading",
                   m["box"] and m["btn"] and m["apply"] and m["line"] == "Reading your request…", str(m))
            w.shoot("%s_it1_text_reading" % tag, widths=(1440,) + WINDOWS, prep=T_IN_VIEW)
            with page.expect_response(lambda r: "/parse-text-steering" in r.url):
                held[0].fallback()
            page.unroute("**/parse-text-steering*")
            page.wait_for_function("() => !document.getElementById('text-reading').classList.contains('show')")
            m = page.evaluate("""() => ({box: document.getElementById('text-input').disabled,
                btn: document.getElementById('parse-text-btn').disabled, apply: document.getElementById('apply-btn').disabled})""")
            record("text reading over: box and button enabled, Get Recommendations enabled", tag + "_read",
                   not (m["box"] or m["btn"] or m["apply"]), str(m))
        else:
            with page.expect_response(lambda r: "/parse-text-steering" in r.url):
                page.click("#parse-text-btn")
        page.wait_for_timeout(600)
        w.shoot("%s_it1_text_applied" % tag, widths=STEER + (NARROW,) + WINDOWS, prep=T_IN_VIEW)
    else:
        free = [i for i, sel in enumerate(page.evaluate(
            "() => Array.from(document.querySelectorAll('.recommendations-scroll .rec-card')).map(c => c.classList.contains('selected'))"))
            if not sel][:3]
        for i, which in zip(free, (".mark-more", ".mark-more", ".mark-less")):
            with page.expect_response(lambda r: "/example-mark" in r.url):
                page.locator(".recommendations-scroll .rec-card").nth(i).locator(which).click()
            page.wait_for_timeout(250)
        w.shoot("%s_it1_marks_2more_1less" % tag, widths=STEER + (NARROW,) + WINDOWS)
    w.metrics.setdefault("adjust", {})[tag + "_it1"] = {k: v for k, v in get_recommendations(page).items()
                                                        if k in ("status", "steering_changed", "no_change_message",
                                                                 "iteration", "is_final_iteration")}
    w.settle()
    w.shoot("%s_it2_after_first_change" % tag, widths=STEER + (NARROW,) + WINDOWS)
    if c == "T":  # the requests of the block are now the active clauses (chips) and their bars stay
        m = page.evaluate("""() => ({chips: Array.from(document.querySelectorAll('#text-requests-list .text-request-chip')).map(x => x.textContent.replace(/\u00d7/g, '').trim()),
            bars: document.querySelectorAll('#detected-tags-container .text-bridge-row').length})""")
        record("T after the first list: the request's two clauses are chips and their bars stay", tag + "_it2",
               len(m["chips"]) == 2 and m["bars"] > 0, str(m))
    if page.locator("#activity-history-panel").count():
        page.click("#activity-history-panel .activity-header")
        page.wait_for_timeout(300)
        w.shoot("%s_it2_history_open" % tag, widths=WIDE if c == "S" else (1440,))
        page.click("#activity-history-panel .activity-header")
    else:  # the study hides the panel (show_steering_history: false); keep the shot numbers of phase 1
        w.n += 1
        w.metrics.setdefault("history_hidden", []).append(tag)

    # round 2: step 1 (select, confirm) is back and the panel waits for the confirmation
    w.contrast(c)
    w.tab_order(c + "_locked")
    if pos == 0:  # keyboard focus on a movie card (the confirm button, then Tab): the ring and the plot
        page.mouse.move(0, 0)
        page.focus("#approve-preferences-btn")
        page.keyboard.press("Tab")
        page.keyboard.press("Tab")
        page.wait_for_timeout(500)
        w.shoot("%s_it2_keyboard_focus_on_card" % tag, widths=(1440,), viewport_only=True, keep_mouse=True)
        page.evaluate("() => document.activeElement && document.activeElement.blur()")
    select_cards(page, 2)
    w.shoot("%s_it2_two_selected" % tag, widths=(1440,))
    approve(page)
    w.shoot("%s_it2_approved" % tag, widths=STEER + WINDOWS)
    if c == "T":  # the active clauses as chips (top of the panel), then their bars: the panel is open after the confirmation
        w.shoot("%s_it2_chips_and_bars" % tag, widths=((1440, 900), (1280, 600)))
        w.shoot("%s_it2_bars_in_view" % tag, widths=((1280, 600),), prep=T_IN_VIEW)
    w.tab_order(c + "_unlocked")
    # "Finish with this list" (2026-12-01): next to Get Recommendations from round 2 on, once the selection is confirmed;
    # one in-page confirmation; at 1440x900 and 1280x600 the footer must not wrap or overflow with the extra button
    for size in ((1440, 900), (1280, 600)):
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.wait_for_timeout(150)
        m = page.evaluate(FOOTER_JS)
        record("round 2: 'Finish with this list' with Get Recommendations in the footer; no wrap, overflow or overlap",
               "%s_it2_%dx%d" % (tag, size[0], size[1]), m["ok"], str(m))
        page.click("#finish-early-btn")
        page.wait_for_selector("#finish-confirm:not([hidden])")
        m = page.evaluate(FOOTER_JS)
        record("round 2: the in-page confirmation fits the panel, both buttons in the window",
               "%s_it2_confirm_%dx%d" % (tag, size[0], size[1]), m["confirm_ok"], str(m))
        page.click("#finish-no-btn")
    page.set_viewport_size({"width": 1440, "height": 900})
    w.shoot("%s_it2_finish_offered" % tag, widths=WINDOWS)
    page.click("#finish-early-btn")
    page.wait_for_selector("#finish-confirm:not([hidden])")
    w.shoot("%s_it2_finish_confirm" % tag, widths=((1440, 900), (1280, 600)), viewport_only=True)
    page.click("#finish-no-btn")
    if c == "T":
        page.fill("#text-input", TEXT_NOTHING)
        with page.expect_response(lambda r: "/parse-text-steering" in r.url):
            page.press("#text-input", "Enter")
        page.wait_for_timeout(500)
        w.shoot("%s_it2_text_nothing_found" % tag, widths=STEER, prep=T_IN_VIEW)
    # round 2 changes nothing: the next list must say so
    w.metrics["adjust"][tag + "_it2"] = {k: v for k, v in get_recommendations(page).items()
                                         if k in ("status", "steering_changed", "no_change_message", "iteration")}
    w.settle()
    w.shoot("%s_it3_after_no_change" % tag, widths=STEER)
    select_cards(page, 1)
    approve(page)
    if not page.locator("#steering-lock-message.visible").count():
        # round 3 still steers; its list is the last one (the badge then says all iterations are done)
        w.metrics["adjust"][tag + "_it3"] = {k: v for k, v in get_recommendations(page).items()
                                             if k in ("status", "steering_changed", "iteration", "is_final_iteration")}
        w.settle()
        w.shoot("%s_final_list" % tag, widths=STEER)
        select_cards(page, 1)
        approve(page)
    page.wait_for_selector("#steering-lock-message.visible")
    w.shoot("%s_block_complete" % tag)
    with page.expect_navigation(wait_until="commit"):
        page.locator(".lock-msg-btn:visible").first.click()
    arrive(page)
    return tag


FILL_JS = """() => {
    const form = document.getElementById('questionnaireForm'); if (!form) return null;
    const groups = {};
    form.querySelectorAll('input[type=radio]').forEach(r => { (groups[r.name] = groups[r.name] || []).push(r); });
    Object.values(groups).forEach(radios => { if (radios.some(r => r.checked)) return;
        const pick = radios[Math.floor(radios.length / 2)]; pick.checked = true;
        pick.dispatchEvent(new Event('change', { bubbles: true })); });
    form.querySelectorAll('select').forEach(sel => { const o = Array.from(sel.options).find(o => o.value);
        if (o) { sel.value = o.value; sel.dispatchEvent(new Event('change', { bubbles: true })); } });
    form.querySelectorAll('input[type=checkbox][required]').forEach(c => { c.checked = true; });
    form.querySelectorAll('textarea[required], input[type=text][required]').forEach(t => { if (!t.value) t.value = 'UI review'; });
    return Object.keys(groups).length; }"""


def block_questionnaire(w: Walk, tag: str, first: bool):
    page = w.page
    page.wait_for_selector("#questionnaireForm")
    w.settle()
    w.shoot("%s_questionnaire" % tag, widths=WIDE if first else (1440,))
    if first:
        page.click("#questionnaireSubmit")  # empty: what does a participant see?
        page.wait_for_timeout(900)
        if CHECK["on"]:
            q = page.evaluate("""() => { const items = Array.from(document.querySelectorAll('.form-group.q-missing'));
                const groups = new Set(Array.from(document.querySelectorAll('#questionnaireForm [required]'))
                    .map(e => e.closest('.form-group')).filter(Boolean));
                const first = items[0] && items[0].querySelector('label'); const r = first && first.getBoundingClientRect();
                return {marked: items.length, required: groups.size,
                        first_in_view: !!r && r.top >= 0 && r.bottom <= innerHeight}; }""")
            record("questionnaire sent empty: every unanswered item is marked", tag + "_questionnaire",
                   q["marked"] == q["required"] and q["marked"] > 0, str(q))
            record("questionnaire sent empty: the first missing question is in view", tag + "_questionnaire",
                   q["first_in_view"], str(q))
        w.shoot("%s_questionnaire_submit_empty" % tag, widths=(1440,), viewport_only=True)
    elif not w.metrics.get("two_answered"):
        # two answers as in the mockup (p_questionnaire): 6 and 4 for the first two statements (the second block, so
        # no statement carries the marks of an empty submit)
        for name, value in (("p1a_accuracy", 6), ("p1b_novelty", 4)):
            if page.locator('input[name="%s"]' % name).count():
                page.click('label:has(input[name="%s"][value="%d"])' % (name, value))
        page.evaluate("() => window.scrollTo(0, 0)")
        page.wait_for_timeout(200)
        w.shoot("%s_questionnaire_two_answered" % tag, widths=(1440,))
        w.metrics["two_answered"] = tag
    page.evaluate(FILL_JS)
    with page.expect_navigation(wait_until="commit"):
        page.click("#questionnaireSubmit")
    arrive(page)


def final_page(w: Walk):
    page = w.page
    page.wait_for_selector("#questionnaireForm")
    w.settle()
    w.shoot("final_comparison", widths=WIDE)
    if page.locator("#ranking").count():
        cell = lambda f, lab, place: page.locator(  # noqa: E731
            'label.ranking-cell:has(input[name="%s_%s"][value="%d"])' % (f, lab, place))
        cell("r1_preference", "A", 1).click()
        cell("r1_preference", "B", 1).click()  # a tie: the page clears the first
        page.wait_for_timeout(200)
        w.shoot("final_comparison_tie_cleared", widths=(1440,))
        if CHECK["on"]:
            for size in ((1440, 900), (1280, 800)):
                page.set_viewport_size({"width": size[0], "height": size[1]})
                page.wait_for_timeout(200)
                cells = page.evaluate(RANK_JS)
                small = [c for c in cells if c[1] < 38 or c[0] < 38]
                record("ranking buttons >= 38 px high (and wide)", "final_%dx%d" % size, cells and not small,
                       "%d cells, smallest %s" % (len(cells), min(cells, key=lambda c: c[1]) if cells else None))
            page.set_viewport_size({"width": 1440, "height": 900})
        for f, order in {"r1_preference": "ABC", "r2_better_recs": "BCA", "r3_more_control": "CAB",
                         "r4_easier": "ACB"}.items():
            for place, lab in enumerate(order, start=1):
                cell(f, lab, place).click()
    if page.locator('input[name="know_author"]').count():
        page.click('label:has(input[name="know_author"][value="no"])')
    if page.locator("#h_purpose_text").count():
        page.fill("#h_purpose_text", "UI review")
    for sel, val in (("#demo_age_band", "25-34"), ("#demo_field", "cs_it")):
        if page.locator(sel).count():
            page.select_option(sel, val)
    if page.locator('input[name="demo_movie_familiarity"]').count():
        page.click('label:has(input[name="demo_movie_familiarity"][value="4"])')
    w.shoot("final_comparison_filled", widths=(1440,))
    page.evaluate(FILL_JS)
    with page.expect_navigation(wait_until="commit"):
        page.click("#questionnaireSubmit")
    arrive(page)
    page.wait_for_load_state("domcontentloaded")
    w.settle()
    w.shoot("end_page")


def walk(args):
    from playwright.sync_api import sync_playwright

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work or tempfile.mkdtemp(prefix="ui_inprocess_")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    config = Path(args.config).resolve()
    if getattr(args, "skin", "light") != "light":
        # the steering page's look is a study setting (steering_theme), written into the study's config before the real create route
        conf = json.loads(config.read_text(encoding="utf-8"))
        conf["steering_theme"] = args.skin
        config = work / ("study_%s.json" % args.skin)
        config.write_text(json.dumps(conf), encoding="utf-8")
    app = build_app(work, config)
    if args.order:
        fix_block_order(args.order, config)
    guid, conf = create_study(app, config)
    errors, console = [], []
    metrics = {"config": str(config.relative_to(REPO)) if config.is_relative_to(REPO) else str(config), "skin": getattr(args, "skin", "light"), "guid": guid, "app_errors": errors, "console": console,
               "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with sync_playwright() as p:
        browser = p.chromium.launch()  # pipe transport: no port is opened
        metrics["chromium"] = browser.version

        # the Prolific entry's intro (only the consent sentences differ): one shot
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        ctx.route(ORIGIN + "/**", InProcess(app, errors))
        page = ctx.new_page()
        page.goto(ORIGIN + "/sae_steering/join?guid=%s&PROLIFIC_PID=5a9d64f5f6dfdd0001eaa73d&STUDY_ID=ui&SESSION_ID=ui"
                  % guid, wait_until="commit")
        page.wait_for_selector("#startStudyButton")
        w0 = Walk(page, out, metrics)
        w0.n = -1
        w0.settle()
        w0.shoot("intro_prolific_entry", widths=(1440,))
        ctx.close()

        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        ctx.route(ORIGIN + "/**", InProcess(app, errors))
        page = ctx.new_page()
        page.on("console", lambda m: console.append({"type": m.type, "text": m.text[:300], "url": page.url})
                if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: console.append({"type": "pageerror", "text": str(e)[:300], "url": page.url}))
        page.on("requestfailed", lambda r: console.append({"type": "requestfailed", "text": r.url[:200],
                                                            "failure": r.failure}))
        w = Walk(page, out, metrics)
        try:
            participant(w, page, guid, conf)
        except Exception as exc:  # leave a shot of where it stopped, and the logs
            metrics["failed"] = "%s: %s" % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else "")
            print("[ui] FAILED: %s" % metrics["failed"], flush=True)
            try:
                page.screenshot(path=str(out / "zz_failure_1440.png"), full_page=True)
                (out / "zz_failure.html").write_text(page.content(), encoding="utf-8")
            except Exception:
                pass
        metrics["shots"] = w0.shots + w.shots
        metrics["problems"] = PROBLEMS
        if CHECK["on"]:
            errs = [c for c in console if c.get("type") in ("error", "pageerror")]
            record("no console errors", "all pages", not errs, "; ".join(c["text"][:120] for c in errs[:5]))
            record("the walk finished", "all pages", not metrics.get("failed"), metrics.get("failed") or "")
            record("every movie card took a real click", "all pages", not PROBLEMS, str(PROBLEMS[:3]))
            metrics["checks"] = CHECKS
            metrics["slider_cards_in_view"] = CARD_COUNTS
            for size, rows in sorted(CARD_COUNTS.items()):
                print("[ui] S slider cards in view at %s: %s" % (size, ", ".join("%s=%d" % r for r in rows)), flush=True)
        browser.close()
    import shutil

    cache = (REPO / "server" / "cache" / "sae_steering" / guid).resolve()
    if cache.parent == (REPO / "server" / "cache" / "sae_steering").resolve() and cache.is_dir():
        shutil.rmtree(cache)  # the questionnaire copy create-user-study made for this throwaway study
    metrics["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
    print("[ui] %d shot states, %d app errors, %d console messages -> %s" % (
        len(metrics["shots"]), len(errors), len(console), out), flush=True)
    if CHECK["on"]:
        bad = [c for c in CHECKS if not c["ok"]]
        lines = ["%s  %-60s %-40s %s" % ("ok  " if c["ok"] else "FAIL", c["what"][:60], c["where"][:40], c["detail"][:160])
                 for c in CHECKS]
        summary = "[ui] checks: %d run, %d failed" % (len(CHECKS), len(bad))
        (out / "checks.txt").write_text("\n".join(lines + [summary]) + "\n", encoding="utf-8")
        for c in bad:
            print("[ui] CHECK FAILED: %s @ %s: %s" % (c["what"], c["where"], c["detail"][:200]), flush=True)
        print(summary, flush=True)
        if bad:
            return 1
    return 1 if metrics.get("failed") else 0


def participant(w, page, guid, conf):
    page.goto(ORIGIN + "/sae_steering/join?guid=%s" % guid, wait_until="commit")
    page.wait_for_selector("#startStudyButton")
    w.settle()
    w.shoot("intro_consent_direct_entry")
    w.contrast("intro")
    page.check("#consentCheckbox")
    w.shoot("intro_consent_ticked", widths=(1440,), viewport_only=True)
    page.click("#startStudyButton")
    page.wait_for_url(lambda u: "/preference-elicitation" in u, timeout=60000)
    page.wait_for_function("() => document.querySelectorAll('.movie-card').length >= 5", timeout=60000)
    w.settle(1200)
    w.shoot("elicitation_empty")
    w.contrast("elicitation")
    if CHECK["on"]:
        check_elicitation_footer(w, "elicitation_empty")
    cards = page.locator(".movie-card")
    for i in (0, 3):   # as the mockup (p_elicitation): the first and the fourth poster
        cards.nth(i).click()
        page.wait_for_timeout(150)
    w.shoot("elicitation_two_picked", widths=(1440,), viewport_only=True)
    for i in (5, 7, 9):
        cards.nth(i).click()
        page.wait_for_timeout(150)
    w.shoot("elicitation_five_picked")
    page.click("button[name=finish_elicitation]")
    page.wait_for_url(lambda u: "/sae_steering/goal" in u or "/sae_steering/steering" in u, timeout=60000)
    arrive(page)
    n_blocks = len(conf["models"])
    for pos in range(n_blocks):
        if "/sae_steering/goal" in page.url:
            page.wait_for_selector("#goal")
            w.settle()
            w.shoot("block%d_goal" % (pos + 1), widths=WIDE if pos == 0 else (1440,))
            page.fill("#goal", GOAL)
            with page.expect_navigation(wait_until="commit"):
                page.click("#goalSubmit")
            arrive(page)
        tag = block(w, pos)
        block_questionnaire(w, tag, first=pos == 0)
    final_page(w)


# ---- the researcher pages (UI fix 2026-11-28, admin pass) ----------------------------------------------------

ADMIN = ("qa@example.com", "qa-walkthrough")
UPLOADED = []   # questionnaire files the walk uploaded (removed at the end)
PASTED_QUESTIONNAIRE = "<div class=\"q-wrap\"><div class=\"card mb-3\"><div class=\"card-header\">QA pasted questionnaire</div><div class=\"card-body\">" + "".join(
    "<div class=\"form-group\"><label class=\"font-weight-bold\">QA statement %d.</label><div class=\"likert-row\">%s</div>"
    "<div class=\"likert-anchors\"><span>Strongly disagree</span><span>Indifferent</span><span>Strongly agree</span></div></div>"
    % (k, "".join("<label><input type=\"radio\" name=\"qa_pasted_%d\" value=\"%d\"%s><span>%d</span></label>"
                  % (k, v, " required" if v == 1 else "", v) for v in range(1, 8))) for k in range(1, 10)) + "</div></div></div>"
CONFIGS = {"interface-study": QA / "configs" / "study_s_vs_t.json", "three-way": QA / "configs" / "study_s_t_c.json"}
FORM_BASE = QA / "configs" / "study_s_t_c_feature.json"   # the create form's fixed design (study_presets.py)


def admin_walk(args):
    """Shoot the researcher pages (login, sign-up, administration empty and with studies, the create form with its
    fixed design and with the custom configuration open, results, notify). Studies are made from the two config files
    by the JSON endpoint (--admin) or through the form itself (--admin-form: click the choice, press Create study; the
    stored settings are compared with the file, and custom studies are made with the form's controls). Their join links
    and settings go to <out>/created.json, for qa/walkthrough.py --inprocess --work <work> --join-url ..."""
    from playwright.sync_api import sync_playwright

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work or tempfile.mkdtemp(prefix="ui_admin_")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    app = build_app(work, Path(args.config).resolve())
    errors, console, created = [], [], []
    metrics = {"mode": "admin-form" if args.admin_form else "admin", "work": str(work), "app_errors": errors,
               "console": console, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        handler = InProcess(app, errors, redirects="state")
        ctx.route(ORIGIN + "/**", handler)
        page = ctx.new_page()
        page.on("console", lambda m: console.append({"type": m.type, "text": m.text[:300], "url": page.url})
                if m.type == "error" else None)
        page.on("pageerror", lambda e: console.append({"type": "pageerror", "text": str(e)[:300], "url": page.url}))
        api = InProcessRequest(handler)
        w = Walk(page, out, metrics)

        def go(path):
            page.goto(ORIGIN + path, wait_until="commit")
            arrive(page)
            w.settle(600)

        go("/login")
        w.shoot("login")
        go("/signup")
        w.shoot("signup")
        # the pages post with fetch and follow response.redirected, which an in-process route cannot signal: the
        # account is made with the same two posts
        token = re.search(r'csrf_token\W+value="([^"]+)"|csrf_token: "([^"]+)"|csrfToken: "([^"]+)"', page.content())
        token = next(t for t in token.groups() if t) if token else ""
        api.post("/signup", form={"email": ADMIN[0], "password": ADMIN[1], "csrf_token": token})
        go("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"|csrfToken: "([^"]+)"', page.content())
        token = next(t for t in token.groups() if t) if token else ""
        resp = api.post("/login", form={"email": ADMIN[0], "password": ADMIN[1], "csrf_token": token})
        record("admin sign-up and login", "login", urlparse(resp.url).path.startswith("/administration"), resp.url)
        go("/administration")
        w.shoot("admin_empty")
        go("/sae_steering/create")
        w.shoot("create_default")
        open_groups(page)                            # the recruitment fields are in a collapsed group
        page.fill("#study-name", "December pilot")   # the interface comparison, named
        w.shoot("create_three_way_named")
        page.fill("#study-name", "")
        choices = page.eval_on_selector_all('input[name="study-design"]', "els => els.map(e => e.value)")
        metrics["design_choices"] = choices
        for value in choices:
            if value == "custom":
                continue
            page.check('input[name="study-design"][value="%s"]' % value)
            page.wait_for_timeout(300)
            w.shoot("create_preset_%s" % value)
        page.check('input[name="study-design"][value="custom"]')
        page.evaluate("() => document.querySelectorAll('details').forEach(d => { d.open = true; })")
        page.wait_for_timeout(400)
        w.shoot("create_custom_open")

        def newest_study():
            studies = api.get("/existing-user-studies").json()
            return max(studies, key=lambda s: s["id"]) if studies else None

        def keep(how, study, expected=None):
            settings = json.loads(study["settings"])
            row = {"how": how, "guid": study["guid"], "join_url": urljoin(ORIGIN + "/", study["join_url"]),
                   "initialized": study["initialized"], "active": study["active"], "error": study["error"],
                   "settings": settings}
            created.append(row)
            if expected is not None:
                record("the stored settings equal the config file (+ the completion code)", how,
                       settings == expected, "differs: %s" % sorted(
                           k for k in set(settings) | set(expected) if settings.get(k) != expected.get(k)))
            return row

        if args.admin_mockup:  # the mockups' states: three studies, one unnamed and deactivated; the custom design
            mock = [("three-way", "December pilot"), ("three-way", "Walkthrough test"), ("interface-study", "")]
            for how, name in mock:
                conf = json.loads(CONFIGS[how].read_text(encoding="utf-8"))
                if name:
                    conf["study_name"] = name
                api.post("/create-user-study", data=json.dumps({"parent_plugin": "sae_steering", "config": conf}),
                         headers={"Content-Type": "application/json", "X-CSRFToken": csrf_of(page)})
                keep("mockup:%s" % (name or "unnamed"), newest_study())
            api.post("/user-study-active", data=json.dumps({"user_study_id": newest_study()["id"], "active": False}),
                     headers={"Content-Type": "application/json", "X-CSRFToken": csrf_of(page)})
            go("/sae_steering/create")
            page.check('input[name="study-design"][value="custom"]')
            page.wait_for_timeout(300)
            open_groups(page)
            page.check("#q-mode-each")
            page.click("#paste-questionnaire-2")
            page.fill("#paste-text-2", PASTED_QUESTIONNAIRE)
            with page.expect_response(lambda r: "/utils/upload" in r.url):
                page.click("#paste-use-2")
            page.wait_for_selector("#q-note-2")
            stored = page.eval_on_selector("#q-select-2", "el => el.value")
            UPLOADED.append(REPO / "server" / "cache" / "sae_steering" / "uploads" / stored)
            w.shoot("create_custom_each_pasted")
        elif not args.admin_form:  # the studies by the JSON endpoint, as the walkthrough makes them
            for how, path in CONFIGS.items():
                conf = json.loads(path.read_text(encoding="utf-8"))
                api.post("/create-user-study", data=json.dumps({"parent_plugin": "sae_steering", "config": conf}),
                         headers={"Content-Type": "application/json", "X-CSRFToken": csrf_of(page)})
                keep("json:" + how, newest_study())
        else:
            form_studies(page, go, w, newest_study, keep, choices)
        go("/administration")
        w.shoot("admin_studies")
        if created:
            go("/sae_steering/results?guid=%s" % created[0]["guid"])
            page.wait_for_timeout(800)
            w.shoot("results")
            go("/notify?guid=%s" % created[0]["guid"])
            w.shoot("notify")
        metrics["shots"] = w.shots
        browser.close()
    root = (REPO / "server" / "cache" / "sae_steering").resolve()
    for f in UPLOADED:  # the questionnaires this walk uploaded or pasted (only those)
        f = Path(f).resolve()
        if f.parent == root / "uploads" and f.is_file():
            f.unlink()
    for row in created:  # the throwaway studies' questionnaire copies (the walkthrough makes its own when it joins)
        cache = (root / row["guid"]).resolve()
        if cache.parent == root and cache.is_dir():
            import shutil

            shutil.rmtree(cache)
    errs = [c for c in console if c["type"] in ("error", "pageerror")]
    record("no console errors on the researcher pages", "all", not errs, "; ".join(c["text"][:120] for c in errs[:5]))
    record("no app errors", "all", not errors, str(errors[:3]))
    (out / "created.json").write_text(json.dumps(created, indent=1), encoding="utf-8")
    for row in created:  # each study's settings on its own, for qa/walkthrough.py --config (names, controls, options)
        (out / ("settings_%s.json" % re.sub(r"[^a-z0-9-]+", "_", row["how"]))).write_text(
            json.dumps(row["settings"], indent=1), encoding="utf-8")
    metrics["checks"] = CHECKS
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
    bad = [c for c in CHECKS if not c["ok"]]
    for c in CHECKS:
        print("[ui] %s %s @ %s: %s" % ("ok  " if c["ok"] else "FAIL", c["what"], c["where"], c["detail"][:200]), flush=True)
    print("[ui] admin: %d studies, %d checks, %d failed; work %s" % (len(created), len(CHECKS), len(bad), work), flush=True)
    return 1 if bad else 0


# ---- the study dashboard and the participant page (rebuild of 2026-11-28) -------------------------------------------

SIM_ADMIN = "sim-admin@example.org"   # the account qa/simulate_study.py creates (an administrator)
DASH_NAME, DASH_NEEDED = "December pilot", 100
# where each in-progress drop-out of the simulation is (its key's number -> minutes in the study, seconds since its
# last event); the same drop-outs of the other channel joined 4 to 6 hours ago and count as "left"
DASH_LIVE = {3: (1, 5), 7: (4, 30), 11: (17, 12), 15: (12, 75), 17: (21, 48), 19: (29, 120)}

DASH_JS = r"""() => {
  const t = id => { const e = document.getElementById(id); return e ? e.textContent.trim() : null; };
  const cards = {};
  document.querySelectorAll('#use-cards .use').forEach(c => {
    const v = {}; c.querySelectorAll('dd[data-k]').forEach(d => { v[d.dataset.k] = d.textContent.trim(); });
    const sub = c.querySelector('.sub');
    cards[c.dataset.approach] = {values: v, started: sub.dataset.started, finished: sub.dataset.finished}; });
  const rows = sel => Array.from(document.querySelectorAll(sel)).map(r => Array.from(r.cells).map(c => c.textContent.trim()));
  return {
    k: {finished: t('k-finished'), now: t('k-now'), left: t('k-left'), out: t('k-out'), outLine: t('k-out-l'),
        attention: t('k-attention'), bar: (document.getElementById('k-bar') || {style: {}}).style.width || null},
    health: {state: t('h-state'), epm: t('h-epm'), errors: t('h-errors'), outbox: t('h-outbox'), missing: t('h-missing')},
    live: Array.from(document.querySelectorAll('#live-body tr')).map(r => ({pid: Number(r.dataset.pid),
          code: r.cells[0].textContent.trim(), where: r.querySelector('.where').childNodes[0].textContent.trim(),
          dots: r.querySelectorAll('.steps4 i.on').length})),
    cards, order: rows('#order-body tr'),
    participants: Array.from(document.querySelectorAll('#participants-body tr')).map(r => ({pid: Number(r.dataset.pid),
          status: r.dataset.status, attention: r.querySelector('td.attn').textContent.trim(),
          code: r.querySelector('code.pcode').textContent.trim()})),
    progress: Array.from(document.querySelectorAll('#progress-body tr')).map(r => ({kind: r.dataset.kind,
          approach: r.dataset.approach, cells: Array.from(r.cells).slice(1).map(c => c.textContent.trim())})),
    ratings: rows('#ratings-table tbody tr'), ranks: rows('#ranks-table tbody tr'),
    ratingsHead: Array.from(document.querySelectorAll('#ratings-table thead th')).map(c => c.textContent.trim()),
  }; }"""


def _num(value, digits=2):
    """The dashboard's num() in Python: the endpoint's figure to ``digits`` decimals, without trailing zeros."""
    if value is None:
        return "–"
    x = float(value)
    if x.is_integer():
        return str(int(x))
    return (("%." + str(digits) + "f") % x).rstrip("0").rstrip(".")


def _age_simulation(db, now):
    """Spread the simulation's participants over realistic times (it runs 80 participants in about a minute): each
    participation's events keep their order and are stretched linearly to a plausible duration; finishers end in the
    last hours, the drop-outs of DASH_LIVE (Prolific channel) are still in the study, the other channel's drop-outs
    joined 4 to 6 hours ago (left). Only the times change."""
    import datetime as dt

    from server.platform.eventlog.models import StudyEvent
    from server.platform.persistence.base_models import Participation

    parts = Participation.query.order_by(Participation.id).all()
    for p in parts:
        evs = StudyEvent.query.filter(StudyEvent.participation_id == p.id).order_by(StudyEvent.seq).all()
        times = [e.server_ts for e in evs] + [x for x in (p.time_joined, p.time_finished) if x]
        t0, t1 = min(times), max(times)
        span = max((t1 - t0).total_seconds(), 1e-3)
        extra = json.loads(p.extra_data or "{}")
        number = (p.id - 1) % 40 + 1
        if p.time_finished is not None:
            minutes = 22 + (p.id * 7) % 15
            end = now - dt.timedelta(minutes=5 + (p.id * 37) % 170)
        elif extra.get("channel") == "prolific" and number in DASH_LIVE:
            minutes, last_s = DASH_LIVE[number]
            end = now - dt.timedelta(seconds=last_s)
        else:
            minutes = DASH_LIVE.get(number, (10, 0))[0]
            end = now - dt.timedelta(hours=4, minutes=p.id % 120) + dt.timedelta(minutes=minutes)
        start = end - dt.timedelta(minutes=minutes)

        def move(ts):
            return start + dt.timedelta(seconds=(ts - t0).total_seconds() / span * minutes * 60)

        for e in evs:
            e.server_ts = move(e.server_ts)
            if e.client_ts is not None:
                e.client_ts = move(e.client_ts)
        p.time_joined = move(p.time_joined)
        if p.time_finished is not None:
            p.time_finished = move(p.time_finished)
    db.session.commit()


def dashboard_walk(args):
    """--dashboard: the study dashboard and the participant page on a stubbed simulation (80 participants, both entry
    channels, drop-outs) brought into the mockup's state: a name and a number of participants needed, finishers over
    the last hours, six drop-outs still in the study at different places, six left, one test and one withdrawn. Shots of
    every tab (1440 and 1280), the closed study with its answers, the empty and odd states and the journeys of a
    finisher and of drop-outs; checks that every figure on the page equals the audited endpoints' value."""
    import datetime as dt
    import shutil
    import subprocess

    from playwright.sync_api import sync_playwright

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work or tempfile.mkdtemp(prefix="ui_dash_")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    made_sim = None
    if args.sim:
        sim_dir = Path(args.sim).resolve()
    else:  # a fresh stubbed simulation in a temporary folder inside qa/sim/ (removed at the end)
        sim_dir = made_sim = (QA / "sim" / ("_ui_dashboard_%d" % os.getpid())).resolve()
        env = dict(os.environ, APP_SECRET_KEY=os.environ.get("APP_SECRET_KEY", "ui-inprocess"))
        subprocess.run([sys.executable, str(QA / "simulate_study.py"), "--fake-recommender", "--config",
                        str(QA / "configs" / "study_s_t_c.json"), "--out", str(sim_dir)], check=True, cwd=str(work),
                       env=env, stdout=subprocess.DEVNULL)
    sim_guid = json.loads((sim_dir / "generator.json").read_text(encoding="utf-8"))["guid"]
    shutil.copyfile(sim_dir / "sim.sqlite", work / "ui.sqlite")
    app = build_app(work, QA / "configs" / "study_s_t_c.json")
    errors, console = [], []
    metrics = {"mode": "dashboard", "work": str(work), "sim": str(sim_dir), "app_errors": errors, "console": console}
    from server.platform.persistence.base_models import Participation, UserStudy
    from server.platform.persistence.db import db
    from server.plugins.steering.service.study_monitor import set_flag

    now = dt.datetime.utcnow()
    with app.app_context():
        study = UserStudy.query.filter_by(guid=sim_guid).first()
        settings = json.loads(study.settings)
        settings.update(study_name=DASH_NAME, participants_needed=DASH_NEEDED)
        study.settings = json.dumps(settings)
        study.time_created = now - dt.timedelta(days=1, hours=3)
        db.session.commit()
        _age_simulation(db, now)
        finishers = [p for p in Participation.query.order_by(Participation.id) if p.time_finished is not None]
        flagged = {"test": finishers[1].id, "withdrawn": finishers[-2].id}
        for flag, pid in flagged.items():
            set_flag(db.session.get(Participation, pid), flag, True)
        # the empty and odd states: a study nobody joined yet, one being set up, one whose set-up failed
        base = dict(creator=SIM_ADMIN, parent_plugin="sae_steering", time_created=now - dt.timedelta(hours=2))
        odd = {}
        for key, name, init, active, error in (
                ("empty", "January study", True, True, None), ("setting_up", "", False, False, None),
                ("failed", "Second pilot", False, False,
                 "Traceback (most recent call last):\n  ...\nRuntimeError: the SAE model file TopKSAE-1024.pt is missing")):
            conf = json.loads((QA / "configs" / "study_s_t_c.json").read_text(encoding="utf-8"))
            if name:
                conf["study_name"] = name
            s = UserStudy(guid="qa-dash-%s" % key, settings=json.dumps(conf), active=active, initialized=init,
                          initialization_error=error, **base)
            db.session.add(s)
            db.session.commit()
            odd[key] = s.guid
        metrics.update(guid=sim_guid, flagged=flagged, odd=odd)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        handler = InProcess(app, errors, redirects="state")
        with handler.client.session_transaction(base_url=ORIGIN) as s:  # the cookie of the browser's origin
            s["_user_id"] = SIM_ADMIN
            s["_fresh"] = True
        ctx.route(ORIGIN + "/**", handler)
        page = ctx.new_page()
        page.on("console", lambda m: console.append({"type": m.type, "text": m.text[:300], "url": page.url})
                if m.type == "error" else None)
        page.on("pageerror", lambda e: console.append({"type": "pageerror", "text": str(e)[:300], "url": page.url}))
        api = InProcessRequest(handler)
        w = Walk(page, out, metrics)

        def dashboard(guid, tab="use"):
            page.goto("%s/sae_steering/results?guid=%s#%s" % (ORIGIN, guid, tab), wait_until="commit")
            arrive(page)
            try:
                page.wait_for_function("() => (document.getElementById('dashboard') || {dataset: {}}).dataset.ready === '1'",
                                       timeout=60000)
            except Exception:
                print("[ui] the dashboard did not load: %s %s" % (page.url, page.content()[:600]), flush=True)
                raise
            w.settle(700)

        def tab(name):
            page.click("#tabs [data-tab=%s]" % name)
            page.wait_for_timeout(500)

        def journey(pid):
            page.goto("%s/sae_steering/results/participant/%d" % (ORIGIN, pid), wait_until="commit")
            arrive(page)
            w.settle(500)

        guid = sim_guid
        status_before = api.get("/eventlog/admin/status/%s" % guid).json()
        dashboard(guid)
        truth = {"status_before": status_before,"monitor": api.get("/sae_steering/study-monitor/%s" % guid).json(),
                 "fetch": api.get("/sae_steering/fetch-results/%s" % guid).json(),
                 "status": api.get("/eventlog/admin/status/%s" % guid).json(),
                 "dash": api.get("/sae_steering/dashboard-data/%s" % guid).json()}
        w.shoot("dashboard_use")
        seen = page.evaluate(DASH_JS)
        truth["status_after"] = api.get("/eventlog/admin/status/%s" % guid).json()
        check_dashboard_figures(seen, truth, open_study=True)
        tab("order")
        w.shoot("dashboard_order")
        check_dashboard_figures(page.evaluate(DASH_JS), truth, open_study=True, part="order")
        tab("participants")
        w.shoot("dashboard_participants")
        check_dashboard_figures(page.evaluate(DASH_JS), truth, open_study=True, part="participants")
        page.select_option("#filter-status", "not-finished")
        page.wait_for_timeout(300)
        w.shoot("dashboard_participants_not_finished", widths=(1440,))
        page.select_option("#filter-status", "")
        page.wait_for_timeout(300)
        # marking from a row: its menu, the confirmation in the row, then the counts follow (one more test)
        target = page.eval_on_selector("#participants-body tr[data-status=completed]", "r => Number(r.dataset.pid)")
        row = "#participants-body tr[data-pid='%d']" % target
        before = int(page.inner_text("#k-out"))
        page.click(row + " details.menu > summary")
        page.click(row + " [data-flag=test]")
        page.wait_for_selector(row + " [data-confirm=test]")
        page.locator(row).scroll_into_view_if_needed()
        w.n += 1
        page.screenshot(path=str(out / ("%02d_dashboard_participants_mark_confirm_1440.png" % w.n)))
        with page.expect_response(lambda r: r.url.endswith("/participation/%d/flag" % target)):
            page.click(row + " [data-confirm=test]")
        page.wait_for_function("n => Number(document.getElementById('k-out').textContent) === n", arg=before + 1,
                               timeout=20000)
        page.wait_for_timeout(500)
        record("marking a participant as a test from its row: confirmed, then left out of the counts", "participants",
               page.get_attribute(row, "data-status") == "test"
               and api.get("/sae_steering/study-monitor/%s" % guid).json()["totals"]["test"] == 2,
               "row %s" % page.get_attribute(row, "data-status"))
        # the endpoints again: the questionnaires are checked against the counts after the mark
        truth.update(monitor=api.get("/sae_steering/study-monitor/%s" % guid).json(),
                     fetch=api.get("/sae_steering/fetch-results/%s" % guid).json(),
                     dash=api.get("/sae_steering/dashboard-data/%s" % guid).json())
        tab("questionnaires")
        w.shoot("dashboard_questionnaires_open")
        check_dashboard_figures(page.evaluate(DASH_JS), truth, open_study=True, part="questionnaires")
        tab("use")
        page.click("#downloads > summary")
        page.wait_for_timeout(300)
        w.shoot("dashboard_downloads_menu", widths=(1440,), viewport_only=True)
        page.keyboard.press("Escape")

        # the participant page: a finisher, one still in the study, one who left
        fetch_rows = {r["participation_id"]: r for r in truth["fetch"]["participants_table"]}
        finisher = next(pid for pid, r in sorted(fetch_rows.items()) if r["status"] == "completed"
                        and (r["prolific"] or {}).get("pid") and pid != target)
        live = sorted(r["participation_id"] for r in truth["monitor"]["live"])
        left = sorted(pid for pid, r in fetch_rows.items() if r["status"] == "abandoned")
        in_round = next((r["participation_id"] for r in truth["monitor"]["live"] if r["where"]["stage"] == "round"), live[0])
        for name, pid in (("journey_finisher", finisher), ("journey_dropout_left", left[2] if len(left) > 2 else left[0]),
                          ("journey_dropout_in_study", in_round)):
            journey(pid)
            w.shoot(name)
            check_journey(page, api, pid, name)
            if name == "journey_finisher":  # a long list of movies opens on a click (the outline's groups first: 2026-12-17)
                page.click("#open-all")
                page.wait_for_timeout(200)
                page.click("#timeline details.movies >> nth=0")
                page.wait_for_timeout(200)
                w.shoot("journey_finisher_movies_open", widths=(1440,), viewport_only=True)
        check_participant_download(api, page, finisher)

        # closed: the answers appear (the endpoint sends them)
        dashboard(guid)
        page.click("#toggle-btn")
        page.wait_for_timeout(200)
        w.shoot("dashboard_close_confirm", widths=(1440,), viewport_only=True)
        with page.expect_navigation():
            page.click("#toggle-ok")
        arrive(page)
        page.wait_for_function("() => document.getElementById('dashboard').dataset.ready === '1'", timeout=60000)
        w.settle(700)
        record("closing the study from the dashboard closes it", "closed",
               page.inner_text("#study-status").strip() == "Closed", page.inner_text("#study-status"))
        closed = {"fetch": api.get("/sae_steering/fetch-results/%s" % guid).json(),
                  "dash": api.get("/sae_steering/dashboard-data/%s" % guid).json(),
                  "monitor": api.get("/sae_steering/study-monitor/%s" % guid).json(),
                  "status": api.get("/eventlog/admin/status/%s" % guid).json()}
        w.shoot("dashboard_closed_use")
        tab("questionnaires")
        w.shoot("dashboard_closed_questionnaires")
        check_dashboard_figures(page.evaluate(DASH_JS), closed, open_study=False, part="questionnaires")
        journey(finisher)
        w.shoot("journey_finisher_closed")
        record("the closed study's participant page shows the answers", "journey closed",
               "answers are shown here when the study is closed" not in page.inner_text("#timeline"), "")
        dashboard(guid)
        page.click("#toggle-btn")
        with page.expect_navigation():
            page.click("#toggle-ok")
        arrive(page)

        # the empty and odd states
        for key, gid in odd.items():
            dashboard(gid)
            w.shoot("dashboard_%s" % key)
            if key == "empty":
                record("nobody in the study: the live table says so", "empty",
                       page.is_visible("#live-empty") and not page.is_visible("#live-table"), "")
                tab("participants")
                w.shoot("dashboard_empty_participants", widths=(1440,))
            else:
                record("a study that is not set up has no link to copy", key, page.is_disabled("#copy-link"), "")
        metrics["shots"] = w.shots
        browser.close()
    root = (REPO / "server" / "cache" / "sae_steering").resolve()
    if made_sim is not None:
        for _ in range(5):  # the mounted work tree sometimes refuses the last rmdir at once
            shutil.rmtree(made_sim, ignore_errors=True)
            if not made_sim.exists():
                break
            time.sleep(1)
        cache = (root / sim_guid).resolve()
        if cache.parent == root and cache.is_dir():
            shutil.rmtree(cache)
    errs = [c for c in console if c["type"] in ("error", "pageerror")]
    record("no console errors on the dashboard and the participant pages", "all", not errs,
           "; ".join(c["text"][:120] for c in errs[:5]))
    record("no app errors", "all", not errors, str(errors[:3]))
    metrics["checks"] = CHECKS
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
    bad = [c for c in CHECKS if not c["ok"]]
    for c in CHECKS:
        print("[ui] %s %s @ %s: %s" % ("ok  " if c["ok"] else "FAIL", c["what"], c["where"], c["detail"][:200]), flush=True)
    print("[ui] dashboard: %d checks, %d failed; work %s" % (len(CHECKS), len(bad), work), flush=True)
    return 1 if bad else 0


def check_dashboard_figures(seen, truth, open_study=True, part="use"):
    """The figures read from the rendered page equal the audited endpoints' values (study-monitor, fetch-results,
    the event log's status), and the answers are shown only for a closed study."""
    m, f, st, d = truth["monitor"], truth["fetch"], truth["status"], truth["dash"]
    where = "dashboard:%s:%s" % ("open" if open_study else "closed", part)
    t = m["totals"]
    if part == "use":
        k = seen["k"]
        record("finished = the monitor's completed = the results' completed", where,
               k["finished"] == str(t["completed"]) == str(f["sample"]["participants_completed"]), str(k))
        record("in the study right now / left without finishing / left out = the monitor's totals", where,
               (k["now"], k["left"], k["out"]) == (str(t["in_progress"]), str(t["abandoned"]), str(t["test"] + t["withdrawn"]))
               and k["outLine"] == "left out: %d test, %d withdrawn" % (t["test"], t["withdrawn"]), str(k))
        rows = f["participants_table"]
        top = max([r["attention_checks"]["total"] for r in rows] or [0])
        failed = sum(1 for r in rows if r["status"] == "completed" and r["attention_checks"]["total"]
                     and r["attention_checks"]["passed"] < top)
        want = ("%d failed an attention check" % failed) if failed else "none failed an attention check"
        record("the finished who failed an attention check (threshold: all checks) = the results' rows", where,
               k["attention"] == want, "%s vs %s" % (k["attention"], want))
        h = seen["health"]
        rates = {_num(x["events_per_minute_5min"], 1)
                 for x in (truth.get("status_before") or st, st, truth.get("status_after") or st)}
        record("recording health = the event log's status (events a minute: read before or after the page)", where,
               h["epm"] in rates and (h["errors"], h["outbox"], h["missing"]) == (
                   str(st["write_errors_last_hour"]), str(st["outbox_backlog"]), str(st["incomplete_participations"])),
               "page %s, status %s %s/%s/%s" % (h, sorted(rates), st["write_errors_last_hour"], st["outbox_backlog"],
                                                 st["incomplete_participations"]))
        live = {r["participation_id"]: r for r in m["live"]}
        in_progress = {r["participation_id"] for r in f["participants_table"] if r["status"] == "in_progress"}
        record("'in the study right now' lists exactly the results' in-progress participants", where,
               {r["pid"] for r in seen["live"]} == set(live) == in_progress and len(live) == t["in_progress"],
               "page %s, monitor %s, results %s" % (sorted(r["pid"] for r in seen["live"]), sorted(live), sorted(in_progress)))
        record("each live row: the monitor's code, place and lists shown", where,
               all(r["code"] == live[r["pid"]]["code"] and r["where"] == live[r["pid"]]["where"]["text"]
                   and r["dots"] == (live[r["pid"]]["where"]["lists_on"] or 0) for r in seen["live"]),
               str(seen["live"][:3]))
        cond = f["approaches"]["conditions"]
        keys = ("selected_per_list", "minutes_per_finished_block", "sliders_moved", "searches", "search_concepts_moved",
                "text_applied", "text_found_nothing", "requests_removed", "c_requests", "marks_removed", "resets")
        bad = []
        for aid, card in seen["cards"].items():
            c = cond[aid]
            for key, value in card["values"].items():
                if key in keys:
                    want = _num(c[key], 1 if key == "minutes_per_finished_block" else 2)
                elif key == "rounds_without_change":
                    want = "%d of %d" % (c["rounds_without_change"], c["rounds"]) if c["rounds"] else "–"
                elif key == "c_more/c_less":
                    want = "%d / %d" % (c["c_more"], c["c_less"])
                else:
                    continue
                if value != want:
                    bad.append((aid, key, value, want))
            if (card["started"], card["finished"]) != (str(c["started"]), str(c["finished"])):
                bad.append((aid, "started/finished", card["started"], card["finished"]))
        record("every figure of the approach cards = results/activity.py's (fetch-results conditions)", where,
               not bad and set(seen["cards"]) == set(cond), str(bad[:4]))
        record("the dashboard's endpoint withholds the answers while the study is open", where,
               open_study == (not d["answers_shown"]) and (not open_study or (
                   "ranks" not in d["approaches"] and all("fields" not in g for g in d["questionnaires"].values()))),
               "answers_shown=%s" % d["answers_shown"])
    if part == "order":
        want = [[r["order"], "Prolific" if r["channel"] == "prolific" else "direct", str(r["completed"]),
                 str(r["in_progress"]), str(r["abandoned"]), str(r["total"])] for r in m["slots"]]
        got = [[row[0], row[1], row[2], row[3], row[4], row[5]] for row in seen["order"]]
        ids = {"Sliders": "s", "Text": "t", "Clicks": "c"}
        got_ids = [[" → ".join(ids.get(x, x) for x in row[0].split(" → "))] + row[1:] for row in got]
        record("order balance = the monitor's slots (order by channel)", where, got_ids == want,
               "page %s / monitor %s" % (got_ids[:2], want[:2]))
    if part == "participants":
        rows = {r["participation_id"]: r for r in f["participants_table"]}
        statuses = {r["pid"]: r["status"] for r in seen["participants"]}
        want = {pid: r["status"] for pid, r in rows.items()}
        want.update({x["participation_id"]: x["flag"] for x in m["flagged"]})
        record("the participants tab lists everyone with the results' status (and the left-out with their mark)", where,
               statuses == want, "page %d rows, want %d" % (len(statuses), len(want)))
        bad = [r for r in seen["participants"] if r["pid"] in rows and rows[r["pid"]]["attention_checks"]["total"]
               and r["attention"] != "%d of %d" % (rows[r["pid"]]["attention_checks"]["passed"],
                                                    rows[r["pid"]]["attention_checks"]["total"])]
        record("each participant's attention checks = the results' row", where, not bad, str(bad[:3]))
        codes = [r["code"] for r in seen["participants"]]
        record("participants are shown by their code only (P- and ten hex digits; no Prolific ID, no e-mail)", where,
               all(re.fullmatch(r"P-[0-9a-f]{10}", c) for c in codes) and len(set(codes)) == len(codes), str(codes[:3]))
    if part == "questionnaires":
        groups = {g["approach_id"]: g for g in f["questionnaires"].values()}
        bad = []
        for r in seen["progress"]:
            g = groups.get(r["approach"] or None) if r["kind"] == "approach" else groups.get(None)
            answered = str((g or {}).get("responses") or 0)
            att = ("%d of %d" % (g["attention_passed"], g["attention_total"])) if g and g["attention_total"] else "no check"
            if r["cells"][1] != answered or r["cells"][3] != att:
                bad.append((r, answered, att))
        record("who answered each questionnaire and its attention checks = the questionnaire monitor's", where,
               not bad and len(seen["progress"]) == len(d["questionnaire_progress"]), str(bad[:2]))
        if open_study:
            record("no answer on the page while the study is open", where,
                   not seen["ratings"] and not seen["ranks"], "%d rating rows" % len(seen["ratings"]))
        else:
            head = seen["ratingsHead"][1:]
            ids = {"Sliders": "s", "Text": "t", "Clicks": "c"}
            bad = []
            for row in seen["ratings"]:
                field = row[0]
                for name, cell in zip(head, row[1:]):
                    s = (groups.get(ids.get(name)) or {}).get("fields", {}).get(field)
                    if s and s["kind"] in ("likert", "numeric") and not cell.startswith(_num(s["mean"]) + " "):
                        bad.append((field, name, cell, s["mean"]))
            ranks = f["approaches"]["ranks"]
            for row in seen["ranks"]:
                for name, cell in zip(head, row[1:]):
                    r = ranks.get(row[0], {}).get(ids.get(name))
                    if r and not cell.startswith("%s first for %d of %d" % (_num(r["mean_rank"]), r["ranked_first"], r["n"])):
                        bad.append((row[0], name, cell, r))
            record("closed study: the ratings and rankings by approach = the questionnaire monitor's", where,
                   not bad and seen["ratings"] and seen["ranks"], str(bad[:3]))


def check_journey(page, api, pid, name):
    """The participant page lists every step of results/steps.py (the journey endpoint's timeline), in order."""
    j = api.get("/sae_steering/journey/%d" % pid).json()
    seqs = page.eval_on_selector_all("#timeline li[data-seq]", "els => els.map(e => Number(e.dataset.seq))")
    want = [t["seq"] for t in j["timeline"]]
    record("the participant page shows every step of the event log in order", name, seqs == want,
           "page %d steps, journey %d" % (len(seqs), len(want)))
    code = page.inner_text(".pcode-h").strip()
    record("the participant page names the participant by their code", name, re.fullmatch(r"P-[0-9a-f]{10}", code) is not None, code)
    if not j["summary"]["finished"]:
        record("a participant who has not finished shows where they stopped", name,
               page.locator("#timeline li.stop").count() == 1, page.inner_text("#timeline li:last-child"))


def check_participant_download(api, page, pid):
    import csv
    import io
    import zipfile

    r = api.get("/sae_steering/results/participant/%d/events" % pid)
    z = zipfile.ZipFile(io.BytesIO(r.body()))
    codes = {row["participant_code"] for row in csv.DictReader(io.StringIO(z.read("events.csv").decode("utf-8")))}
    people = list(csv.DictReader(io.StringIO(z.read("participants.csv").decode("utf-8"))))
    record("the participant's download holds only their rows, under the page's code", "download",
           r.status == 200 and len(codes) == 1 and len(people) == 1 and codes == {people[0]["participant_code"]},
           "codes %s" % sorted(codes)[:3])


def csrf_of(page):
    m = re.search(r"'X-CSRFToken': '([^']+)'|name=\"csrf_token\" value=\"([^\"]+)\"", page.content())
    return next(t for t in m.groups() if t) if m else ""


def open_groups(page):
    """Open the create form's collapsed groups (questionnaires, recruitment and timing, advanced, legacy)."""
    page.evaluate("() => document.querySelectorAll('details').forEach(d => { d.open = true; })")
    page.wait_for_timeout(200)


def form_studies(page, go, w, newest_study, keep, choices):
    """--admin-form: the fixed design through the form (with a name, a completion code and a number of participants),
    the earlier two-interface study loaded in Legacy configurations, then two custom studies made with the form's own
    controls: three approaches (sliders, text, examples) and two (sliders, text)."""
    from server.plugins.steering.study_presets import load_study_presets

    presets = {p["id"]: p for p in load_study_presets()}
    for value in choices:
        if value == "custom" or value not in presets:
            continue
        go("/sae_steering/create")
        page.check('input[name="study-design"][value="%s"]' % value)
        open_groups(page)
        code = "C0DE%s" % value[:3].upper()
        page.fill("#prolific-code", code)
        name = "Pilot via the form"
        page.fill("#study-name", name)
        page.fill("#participants-needed", "60")
        with page.expect_navigation(url=lambda u: "/administration" in u, timeout=60000):
            page.click("#create-study-submit")
        arrive(page)
        expected = dict(presets[value]["config"], prolific_code=code, study_name=name, participants_needed=60)
        keep("form:" + value, newest_study(), expected)
    if "interface-study" in presets:  # the earlier two-interface study: loaded in Legacy configurations, unnamed
        go("/sae_steering/create")
        page.check('input[name="study-design"][value="custom"]')
        open_groups(page)
        page.click('#earlier-design button[data-base="interface-study"]')
        page.wait_for_timeout(300)
        page.fill("#prolific-code", "C0DEINT")
        with page.expect_navigation(url=lambda u: "/administration" in u, timeout=60000):
            page.click("#create-study-submit")
        arrive(page)
        keep("form:interface-study", newest_study(), dict(presets["interface-study"]["config"], prolific_code="C0DEINT"))
    three_way = json.loads(FORM_BASE.read_text(encoding="utf-8"))
    for n, controls in ((3, ("sliders", "text", "examples")), (2, ("sliders", "text"))):
        go("/sae_steering/create")
        page.check('input[name="study-design"][value="custom"]')
        page.wait_for_timeout(300)
        while page.locator("#approach-configs .appr[data-approach]").count() > n:   # remove the last approach (its x button)
            page.click("#remove-approach-%d" % (page.locator("#approach-configs .appr[data-approach]").count() - 1))
            page.wait_for_timeout(200)
        for i, control in enumerate(controls):
            page.select_option("#approach-control-%d" % i, control)
            page.wait_for_timeout(100)
        if n == 3:
            w.shoot("create_custom_three_set")
        with page.expect_navigation(url=lambda u: "/administration" in u, timeout=60000):
            page.click("#create-study-submit")
        arrive(page)
        row = keep("form:custom-%d" % n, newest_study())
        modes = [m.get("steering_mode") for m in row["settings"].get("models") or []]
        record("custom study: one approach per control, as set in the form", "form:custom-%d" % n,
               modes == list(controls), str(modes))
        if n == 3:  # untouched otherwise: the custom configuration starts from the thesis study, so it is that file
            record("an untouched custom configuration stores the thesis config exactly (questionnaires: the same for every "
                   "approach)", "form:custom-3", row["settings"] == three_way,
                   "differs: %s" % sorted(k for k in set(row["settings"]) | set(three_way)
                                          if row["settings"].get(k) != three_way.get(k)))
    # "A different one for each approach": A the block questionnaire, B an old template, C a pasted one
    go("/sae_steering/create")
    page.check('input[name="study-design"][value="custom"]')
    page.wait_for_timeout(300)
    open_groups(page)
    page.check("#q-mode-each")
    page.wait_for_timeout(200)
    page.select_option("#q-select-1", "sae_explicit_feedback_approach_questionnaire.html")
    page.click("#paste-questionnaire-2")
    page.fill("#paste-text-2", PASTED_QUESTIONNAIRE)
    with page.expect_response(lambda r: "/utils/upload" in r.url):
        page.click("#paste-use-2")
    page.wait_for_selector("#q-note-2")
    note = page.inner_text("#q-note-2")
    record("a pasted questionnaire is counted as the upload's (kind, size, statements)", "form:custom-each",
           note.startswith("pasted HTML") and "9 statements" in note, note)
    w.shoot("create_custom_each_pasted")
    with page.expect_navigation(url=lambda u: "/administration" in u, timeout=60000):
        page.click("#create-study-submit")
    arrive(page)
    row = keep("form:custom-each", newest_study())
    files = [m.get("phase_questionnaire_file") for m in row["settings"].get("models") or []]
    pasted = files[2] if len(files) == 3 else ""
    stored = REPO / "server" / "cache" / "sae_steering" / "uploads" / pasted
    UPLOADED.append(stored)
    record("each approach stores its own questionnaire (A block, B old template, C the pasted one)", "form:custom-each",
           files[:2] == ["sae_interface_study_block_questionnaire.html", "sae_explicit_feedback_approach_questionnaire.html"]
           and re.fullmatch(r"[A-Za-z0-9_-]{22}_pasted_questionnaire\.html", pasted or "") is not None, str(files))
    record("the pasted questionnaire is stored with the uploads, word for word", "form:custom-each",
           stored.is_file() and stored.read_text(encoding="utf-8") == PASTED_QUESTIONNAIRE, str(stored))
    record("the end of the study keeps its default (rankings for three approaches)", "form:custom-each",
           row["settings"].get("questionnaire_file") == "sae_interface_study_final_questionnaire_ranks.html",
           str(row["settings"].get("questionnaire_file")))


def rerender(args):
    """Load each saved NN_*.html with JavaScript off and today's static files, screenshot it."""
    from playwright.sync_api import sync_playwright

    src, out = Path(args.rerender).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    static = REPO / "server" / "static"

    def serve(route):
        path = urlparse(route.request.url).path
        if path.startswith("/rerender/"):
            route.fulfill(status=200, body=(src / path[len("/rerender/"):]).read_bytes(),
                          headers={"content-type": "text/html; charset=utf-8"})
            return
        f = (static / path[len("/static/"):]).resolve() if path.startswith("/static/") else None
        if f and static in f.parents and f.is_file():
            route.fulfill(status=200, path=str(f))
        else:
            route.fulfill(status=404, body=b"")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(java_script_enabled=False)
        ctx.route(ORIGIN + "/**", serve)
        page = ctx.new_page()
        for html in sorted(src.glob(args.pattern)):
            page.goto(ORIGIN + "/rerender/" + html.name)
            for w in [int(x) for x in args.widths.split(",")]:
                page.set_viewport_size({"width": w, "height": HEIGHTS.get(w, 900)})
                page.wait_for_timeout(200)
                page.screenshot(path=str(out / ("%s_%d.png" % (html.stem, w))), full_page=True)
            print("[ui] re-rendered %s" % html.name, flush=True)
        browser.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(QA / "screenshots" / time.strftime("%Y-%m-%d")))
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--work", default=None, help="folder for the test databases (default: a new temp folder)")
    ap.add_argument("--rerender", default=None, help="re-render the saved HTML files of this folder")
    ap.add_argument("--pattern", default="*.html")
    ap.add_argument("--widths", default="1440,1280")
    ap.add_argument("--check", action="store_true", help="run the regression checks; exit 1 when one fails")
    ap.add_argument("--skin", choices=("light", "dark"), default="light",
                    help="the steering page's look: the study setting steering_theme (default light, what participants get)")
    ap.add_argument("--order", default="s,c,t", help="the walk's block order as model ids ('' = the app's own)")
    ap.add_argument("--admin", action="store_true", help="shoot the researcher pages instead (see admin_walk)")
    ap.add_argument("--admin-form", action="store_true", help="with --admin: make the studies through the form")
    ap.add_argument("--admin-mockup", action="store_true",
                    help="the researcher pages in the mockups' states (three studies, one unnamed and deactivated; the "
                         "custom design with a different questionnaire on one approach), for qa/compare_mockups.py")
    ap.add_argument("--dashboard", action="store_true",
                    help="the study dashboard and the participant page on a stubbed simulation (see dashboard_walk)")
    ap.add_argument("--sim", default=None, help="with --dashboard: an existing qa/simulate_study.py --fake-recommender "
                                                "--config qa/configs/study_s_t_c.json folder (default: a fresh one)")
    a = ap.parse_args(argv)
    if a.dashboard:
        return dashboard_walk(a)
    if a.admin or a.admin_form or a.admin_mockup:
        return admin_walk(a)
    if a.rerender:
        rerender(a)
        return 0
    CHECK["on"] = a.check
    return walk(a)


if __name__ == "__main__":
    sys.exit(main())
