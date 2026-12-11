const { load, tick } = require('./lib.js');
(async () => {
  const p = load('S_amp.html', (u) => u.endsWith('adjust_features') ? { status: 'success', recommendations: [], iteration: 3, updated_features: [{id:'cluster_3',label:'Other',description:'',movie_count:1}] } : { status: 'ok' });
  await tick(20);
  console.log('grid label:', JSON.stringify(p.q('#slider-card-cluster_1 .slider-label').textContent));
  const s = p.q('#slider-cluster_1'); s.value = 300; s.dispatchEvent(new p.w.Event('input')); s.dispatchEvent(new p.w.Event('change'));
  const s2 = p.q('#slider-cluster_2'); s2.value = 100; s2.dispatchEvent(new p.w.Event('input')); s2.dispatchEvent(new p.w.Event('change'));
  p.q('#apply-btn').click(); await tick(60);
  console.log('history labels:', p.qa('#prev-adjustments-body .slider-label').map(e => e.textContent));
  console.log('log label:', JSON.stringify(p.calls.filter(c => c.url.endsWith('log_ui_event')).map(c => c.body && c.body.label)));
  console.log('aria-label:', p.qa('#prev-adjustments-body input').map(e => e.getAttribute('aria-label')));
  process.exit(0);
})();
