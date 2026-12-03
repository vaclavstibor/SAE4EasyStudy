() => {
  const r = e => { const b = e.getBoundingClientRect(); return [Math.round(b.left * 10) / 10, Math.round(b.top * 10) / 10, Math.round(b.width * 10) / 10, Math.round(b.height * 10) / 10]; };
  const vis = e => { if (!e) return false; const cs = getComputedStyle(e); if (cs.display === 'none' || cs.visibility === 'hidden') return false; const b = e.getBoundingClientRect(); return b.width > 0 && b.height > 0; };
  const out = {W: innerWidth, H: innerHeight};
  const de = document.documentElement, body = document.body;
  out.scroll = {docH: de.scrollHeight, docW: de.scrollWidth, bodyH: body.scrollHeight, bodyW: body.scrollWidth, y: scrollY, x: scrollX};
  out.skin = body.dataset.skin; out.ground = getComputedStyle(body).getPropertyValue('--sk-ground').trim();
  const cards = Array.from(document.querySelectorAll('.recommendations-scroll .rec-card'));
  out.cards = cards.map(r);
  out.n_cards = cards.length;
  out.card_inside = cards.every(c => { const b = c.getBoundingClientRect(); return b.left >= 0 && b.right <= innerWidth + .5 && b.top >= 0 && b.bottom <= innerHeight + .5; });
  const tops = Array.from(new Set(cards.map(c => Math.round(c.getBoundingClientRect().top))));
  out.rows = tops.length; out.per_row = tops.map(t => cards.filter(c => Math.round(c.getBoundingClientRect().top) === t).length);
  const box = sel => { const e = document.querySelector(sel); return e && vis(e) ? r(e) : null; };
  out.console = box('.console'); out.zoneA = box('#zone-coach'); out.zoneB = box('#steering-panel') || box('#final-note'); out.footer = box('#control-footer');
  out.panel = box('#steering-panel'); out.final = box('#final-note'); out.lockmsg = box('#steering-lock-message.visible');
  out.strip = box('#approval-card'); out.list = box('.recommendations-scroll');
  // the main button: the one filled primary that is visible
  const prim = ['#apply-btn', '#approve-preferences-btn', '.lock-msg-btn', '#finish-yes-btn'].map(s => Array.from(document.querySelectorAll(s)).filter(vis)).flat();
  out.primary = prim.map(e => ({id: e.id || e.className.toString().slice(0, 20), box: r(e), inside: (() => { const b = e.getBoundingClientRect(); return b.left >= 0 && b.right <= innerWidth + .5 && b.top >= 0 && b.bottom <= innerHeight + .5; })()}));
  // text smaller than 12 px (visible elements that own text)
  const small = [];
  document.querySelectorAll('body *').forEach(e => {
    if (!vis(e) || e.closest('.sr-only, svg, script, style, #resolutionOverlay') || e.classList.contains('sk-y')) return;
    const own = Array.from(e.childNodes).some(n => n.nodeType === 3 && n.textContent.trim());
    if (!own) return;
    const fs = parseFloat(getComputedStyle(e).fontSize);
    if (fs < 12 - 0.01) small.push([(e.id || e.className || e.tagName).toString().slice(0, 40), fs]);
  });
  out.small_text = small.slice(0, 8);
  // overflow inside the console (clamped-by-design elements are skipped)
  const skip = '.steering-header, #sk-coach-live, .slider-label, .text-request-chip, .mark-btn, .list-name, #list-basis-body, .rec-title, #sliders-container, .steering-lock-target, .sk-coach-steps';
  const ov = [];
  document.querySelectorAll('.console *').forEach(e => {
    if (!vis(e) || e.closest(skip) || e.matches(skip)) return;
    if (e.scrollHeight > e.clientHeight + 1 && getComputedStyle(e).overflowY !== 'visible' && e.clientHeight > 1) ov.push([(e.id || e.className || e.tagName).toString().slice(0, 40), e.scrollHeight, e.clientHeight]);
  });
  out.overflow = ov.slice(0, 8);
  // zone A: the last step inside the zone; zone C: every child inside the footer
  const zA = document.querySelector('#zone-coach'); const steps = zA ? Array.from(zA.querySelectorAll('.sk-step')) : [];
  out.zoneA_fit = zA ? steps.every(s => s.getBoundingClientRect().bottom <= zA.getBoundingClientRect().bottom + 0.5) : null;
  const zc = document.querySelector('#control-footer');
  out.zoneC_fit = zc && vis(zc) ? Array.from(zc.querySelectorAll('button, p, div, span')).filter(vis).every(e => e.getBoundingClientRect().bottom <= zc.getBoundingClientRect().bottom + 0.5 && e.getBoundingClientRect().right <= zc.getBoundingClientRect().right + 0.5) : null;
  const sw = [];
  document.querySelectorAll('.list-head, #approval-copy, #list-basis, #no-change-note, .steer-bar, .sk-strip-name').forEach(e => { if (vis(e) && e.scrollWidth > e.clientWidth + 1) sw.push([(e.id || e.className).toString().slice(0, 30), e.scrollWidth, e.clientWidth]); });
  out.clipped = sw;
  out.strip_two = !!document.querySelector('.list-head.sk-two');
  out.classes = {console: document.querySelector('.console')?.className, section: document.querySelector('#recommendations-section')?.className};
  out.coach = Array.from(document.querySelectorAll('#coach-steps .sk-step')).map(s => (s.className.replace('sk-step ', '') + ': ' + s.textContent.replace(/\s+/g, ' ').trim()));
  out.vars = {};
  ['ph', 'pw', 'con', 'bar', 'st', 'rg', 'lpad', 'gap', 'H'].forEach(k => out.vars[k] = body.style.getPropertyValue('--sk-' + k));
  // ---- B3 additions -------------------------------------------------------------------------------------------
  // clip check: text that must not be cut sideways (the clamped-by-design ones are listed in A0.17 and are NOT here, except chips and
  // labels, which have an ellipsis or a two-line clamp ON PURPOSE: their horizontal scroll width must still fit)
  const clip = [];
  document.querySelectorAll('.slider-label, .text-request-chip, .mark-btn, .list-name, #list-basis, #no-change-note').forEach(e => {
    if (!vis(e)) return;
    if (e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).textOverflow !== 'ellipsis') clip.push([(e.id || e.className).toString().slice(0, 30), e.scrollWidth, e.clientWidth]);
  });
  // the pinned legend of the request chips must be readable whole (it has an ellipsis as a safety net, which must not show)
  document.querySelectorAll('#sk-req-legend, .sk-req-legend').forEach(e => { if (vis(e) && e.textContent.trim() && e.scrollWidth > e.clientWidth + 1) clip.push([(e.id || e.className).toString().slice(0, 30), e.scrollWidth, e.clientWidth]); });
  out.clip = clip.slice(0, 8);
  // rendered-pixel contrast: every visible text node over the real stack of backgrounds (opacity included); text on a poster scrim is
  // measured against the scrim's opaque stop; disabled controls are exempt (A0.18)
  const parse = c => { const m = c.match(/rgba?\(([^)]+)\)/); if (!m) return null; const p = m[1].split(/[ ,/]+/).map(parseFloat); return {r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1}; };
  const lum = c => { const f = v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return .2126 * f(c.r) + .7152 * f(c.g) + .0722 * f(c.b); };
  const over = (t, u) => ({r: t.r * t.a + u.r * (1 - t.a), g: t.g * t.a + u.g * (1 - t.a), b: t.b * t.a + u.b * (1 - t.a), a: 1});
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + .05) / (Math.min(x, y) + .05); };
  const bgOf = e => { const st = []; let p = e; while (p && p.nodeType === 1) { const cs = getComputedStyle(p); const c = parse(cs.backgroundColor); if (c && c.a > 0) { st.push(c); if (c.a >= .999) break; } p = p.parentElement; }
    let b = {r: 255, g: 255, b: 255, a: 1}; for (let i = st.length - 1; i >= 0; i--) b = over(st[i], b); return b; };
  const opac = e => { let o = 1, p = e; while (p && p.nodeType === 1) { o *= parseFloat(getComputedStyle(p).opacity); p = p.parentElement; } return o; };
  const ovRgb = getComputedStyle(body).getPropertyValue('--sk-ov-rgb').split(',').map(x => parseFloat(x));
  const low = [], seen = new Set(); let measured = 0;
  const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const n = walker.currentNode, t = (n.textContent || '').trim(); if (!t) continue;
    const e = n.parentElement; if (!e || !vis(e) || seen.has(e) || e.closest('.sr-only, #resolutionOverlay, script, style, [hidden], [aria-hidden="true"] .sk-glyph')) continue;
    if (e.closest('[disabled], [aria-disabled="true"], .sk-idle, .btn.idle')) continue;
    if (e.matches('.text-request-remove')) continue;   // its glyph is transparent on purpose; the drawn cross is measured below
    seen.add(e);
    const cs = getComputedStyle(e), fg0 = parse(cs.color); if (!fg0) continue;
    const onScrim = !!e.closest('.rec-hover-info');
    const bg = onScrim ? {r: ovRgb[0], g: ovRgb[1], b: ovRgb[2], a: 1} : bgOf(e);
    const o = opac(e), fg = over({r: fg0.r, g: fg0.g, b: fg0.b, a: fg0.a * o}, bg);
    const px = parseFloat(cs.fontSize), bold = parseInt(cs.fontWeight) >= 600, large = px >= 24 || (px >= 18.66 && bold);
    const need = large ? 3 : 4.5, r = ratio(fg, bg); measured++;
    if (r < need) low.push([t.slice(0, 30), +r.toFixed(2), need, (e.id || e.className).toString().slice(0, 24)]);
  }
  // the chip's x is drawn with ::before / ::after (3:1 for a graphic against the chip behind it)
  document.querySelectorAll('.text-request-remove').forEach(e => { if (!vis(e)) return;
    const c = parse(getComputedStyle(e, '::before').backgroundColor), bg = bgOf(e); if (!c) return;
    const r = ratio(over(c, bg), bg); measured++; if (r < 3) low.push(['x (drawn)', +r.toFixed(2), 3, 'text-request-remove']); });
  out.contrast_low = low.slice(0, 8); out.contrast_n = measured;
  // the single primary: visible filled buttons with the accent colour
  const accent = (() => { const d = document.createElement('i'); d.style.color = getComputedStyle(body).getPropertyValue('--sk-accent'); body.appendChild(d); const v = getComputedStyle(d).color.replace(/\s/g, ''); d.remove(); return v; })();
  out.primary_filled = Array.from(document.querySelectorAll('button, a, [role=button]')).filter(e => vis(e) && !e.closest('.loading-overlay.hidden') && getComputedStyle(e).backgroundColor.replace(/\s/g, '') === accent).map(e => e.id || e.textContent.trim().slice(0, 24));
  // cards centred: the margin left of the first card equals the margin right of the last one of the row
  const row0 = cards.filter(c => Math.round(c.getBoundingClientRect().top) === Math.round(cards[0].getBoundingClientRect().top));
  if (row0.length) { const a = row0[0].getBoundingClientRect(), z = row0[row0.length - 1].getBoundingClientRect(); out.centred = [Math.round(a.left), Math.round(innerWidth - z.right)]; }
  out.poster = cards[0] ? (() => { const b = cards[0].querySelector('.rec-poster').getBoundingClientRect(); return [Math.round(b.width), Math.round(b.height)]; })() : null;
  // S: how many of the sliders' tiles lie completely inside the grid box (16 of 16 is the aim at every study window but 1280x600)
  const grid = document.getElementById('sliders-container');
  if (grid && vis(grid)) { const g = grid.getBoundingClientRect(); const t = Array.from(grid.querySelectorAll('.slider-card')).filter(vis);
    out.tiles = {n: t.length, inside: t.filter(e => { const b = e.getBoundingClientRect(); return b.top >= g.top - 0.5 && b.bottom <= g.bottom + 0.5 && b.left >= g.left - 0.5 && b.right <= g.right + 0.5; }).length}; }
  return out;
}
