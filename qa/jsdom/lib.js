// Pages of the study (rendered by mk.py) driven in jsdom: no layout, no CSS, so only the page's logic is checked.
// jsdom is not part of the repository: JSDOM_DIR is the folder that holds node_modules/jsdom (outside the repo).
const { JSDOM, VirtualConsole } = require((process.env.JSDOM_DIR || '.') + '/node_modules/jsdom');
const fs = require('fs');
const OUT = (process.env.JSDOM_OUT || '/tmp/study_ui_jsdom') + '/';
function recs(n, base) { return Array.from({length: n}, (_, i) => ({movie_idx: base + i, title: `Movie ${base+i}, The (19${String(i).padStart(2,'0')})`, url: '', overview: 'Plot', metadata: 'Drama|Comedy'})); }
function load(file, handler, opts = {}) {
  const errors = [], calls = [], nav = [];
  const vc = new VirtualConsole();
  vc.on('jsdomError', e => { if (!/navigation/i.test(e.message)) errors.push(e.detail && e.detail.stack || e.message); else nav.push(1); });
  vc.on('error', (...a) => errors.push(a.join(' ')));
  const dom = new JSDOM(fs.readFileSync(OUT + file, 'utf8'), {
    runScripts: 'dangerously', url: 'http://localhost/steering', pretendToBeVisual: true, virtualConsole: vc,
    beforeParse(w) {
      w.validateScreenResolution = () => true;
      w.fetch = async (url, init) => {
        const body = init && init.body ? JSON.parse(init.body) : null;
        calls.push({ url: String(url), body });
        const r = handler ? await handler(String(url), body, calls) : { status: 'ok' };
        if (r && r.__http) return { ok: false, status: r.__http, json: async () => r.body || {} };
        return { ok: true, status: 200, json: async () => r };
      };
      w.scrollTo = () => {}; w.Element.prototype.scrollIntoView = function () {};
    }
  });
  const d = dom.window.document;
  const q = s => d.querySelector(s), qa = s => Array.from(d.querySelectorAll(s));
  const st = () => ({ step: q('#steer-app').dataset.step, instr: q('#instruction').textContent, h2: qa('h2').length, status: q('#foot-status').textContent.trim(),
    round: q('#round-label').textContent,
    mainVisible: qa('#main-action > *').filter(b => !b.hidden && b.style.display !== 'none').map(b => b.textContent.trim() + (b.disabled ? ' [disabled]' : '')),
    panelInert: q('#steering-panel').hasAttribute('inert'), panelHidden: q('#steering-panel').hidden, histInert: q('#prev-adjustments').hasAttribute('inert'), histHidden: q('#prev-adjustments').hidden,
    cards: qa('.rec-card').length, selected: qa('.rec-card.selected').length, roles: [...new Set(qa('.rec-card').map(c => c.getAttribute('role')))].join('/'),
    done: q('#steer-app').dataset.done, histCount: q('#prev-adjustments-summary').dataset.count });
  return { dom, d, q, qa, st, calls, errors, nav, w: dom.window };
}
const tick = (ms = 20) => new Promise(r => setTimeout(r, ms));
// Update recommendations as a participant gets a list: with nothing changed in the round the page asks first (its
// button reads "Update anyway") and fetches on a second press, which it takes only after 0.7 s (2026-12-29).
async function update(p, ms = 60) {
  p.q('#apply-btn').click();
  await tick(20);
  if (p.q('#apply-btn').textContent.trim() === 'Update anyway') { await tick(800); p.q('#apply-btn').click(); }
  await tick(ms);
}
module.exports = { load, tick, recs, update, OUT };
