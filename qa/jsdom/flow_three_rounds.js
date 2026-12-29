const { load, tick, recs, update } = require('./lib.js');
(async () => {
  for (const k of ['S', 'T', 'C']) {
    console.log('=== ' + k);
    let n = 0;
    const p = load(k + '_list1.html', (url, body) => {
      if (url.endsWith('adjust_features')) { n++; return { status: 'success', recommendations: recs(20, 100 * (n + 1)), iteration: n + 1, is_final_iteration: n === 3, updated_features: n < 3 ? Array.from({length: 16}, (_, i) => ({id: 'cluster_' + (i + 1), label: 'Concept ' + (i + 1), description: '', movie_count: 1})) : undefined }; }
      if (url.endsWith('parse_text_steering')) return { status: 'ok', adjustments: {}, features: [], segments: [], text_bridge_shown: [{label: 'Noir', coef: 0.5}], requests: { active: [], acting: [{key: 'k1', query: 'more noir', sign: 1, count: 1, new: true}], draft_text: 'more noir', shown: [{label:'Noir', coef:0.5}] } };
      return { status: 'ok' };
    });
    const log = (t) => console.log(t.padEnd(26), JSON.stringify(p.st()));
    log('start');
    p.qa('.rec-card')[1].click(); p.qa('.rec-card')[3].click(); await tick(); log('2 selected');
    p.q('#approve-preferences-btn').click(); p.q('#approve-preferences-btn').click(); await tick();
    console.log('approve POSTs after double click:', p.calls.filter(c => c.url.endsWith('approve_preferences')).length);
    log('after Continue');
    p.qa('.rec-card')[5].click(); await tick(); log('click in steer');
    if (k === 'S') { const s = p.q('#slider-cluster_1'); s.value = 300; s.dispatchEvent(new p.w.Event('input')); s.dispatchEvent(new p.w.Event('change')); }
    if (k === 'T') { p.q('#text-input').value = 'more noir'; p.q('#text-input').dispatchEvent(new p.w.Event('input')); }
    if (k === 'C') { p.q('.mark-more').click(); }
    await tick(); log('control changed');
    p.q('#apply-btn').click(); p.q('#apply-btn').click(); log('update in flight'); await tick(60);
    console.log('adjust POSTs:', p.calls.filter(c => c.url.endsWith('adjust_features')).length);
    log('list 2 (select)');
    for (const r of [2, 3]) {
      p.qa('.rec-card')[0].click(); await tick(); p.q('#approve-preferences-btn').click(); await tick();
      log('list ' + r + ' steer');
      await update(p); log('after update ' + r);   // nothing is changed in these rounds: the page asks, then updates
    }
    p.qa('.rec-card')[0].click(); await tick(); log('final: card click');
    p.q('#approve-preferences-btn').click(); await tick(); log('final confirmed; nav=' + p.nav.length);
    console.log('errors', JSON.stringify(p.errors));
  }
  process.exit(0);
})();
