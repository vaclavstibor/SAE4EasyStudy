const { load, tick, recs } = require('./lib.js');
const feats = () => Array.from({length: 16}, (_, i) => ({id: 'cluster_' + (i + 1), label: 'Concept ' + (i + 1), description: '', movie_count: 1}));
(async () => {
  let n = 0;
  const p = load('S_list2_steer.html', (url) => url.endsWith('adjust_features') ? { status: 'success', recommendations: recs(20, 500 + 100 * (++n)), iteration: 2 + n, updated_features: feats() } : { status: 'ok' });
  await tick(30);
  const mv = (id, v) => { const s = p.q('#slider-' + id); s.value = v; s.dispatchEvent(new p.w.Event('input')); s.dispatchEvent(new p.w.Event('change')); };
  console.log('start tiles', p.qa('#sliders-container .slider-card').length);
  mv('cluster_2', 350); mv('cluster_5', 50);
  p.q('#apply-btn').click(); await tick(60);
  console.log('after update: grid', p.qa('#sliders-container .slider-card').length, 'hist', p.qa('#prev-adjustments-body .slider-card').length);
  p.qa('.rec-card')[0].click(); await tick(); p.q('#approve-preferences-btn').click(); await tick();
  p.q('#reset-all-btn').click(); await tick(30);
  console.log('after Reset: grid', p.qa('#sliders-container .slider-card').length, 'hist', p.qa('#prev-adjustments-body .slider-card').length, '| cluster_2 anywhere?', !!p.q('#slider-card-cluster_2'));
  // remove then update: back in grid?
  p.q('#apply-btn').click(); await tick(60);
  console.log('after next update: grid', p.qa('#sliders-container .slider-card').length, 'hist', p.qa('#prev-adjustments-body .slider-card').length);
  process.exit(0);
})();
