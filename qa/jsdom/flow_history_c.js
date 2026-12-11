const { load, tick, recs } = require('./lib.js');
const feats = n => Array.from({length: 16}, (_, i) => ({id: 'cluster_' + (i + 1), label: 'Concept ' + (i + 1), description: '', movie_count: 1}));
(async () => {
  // C: mark, update, history, remove, update
  let n = 0, hist = [];
  let p = load('C_list2_steer.html', (url, body) => {
    if (url.endsWith('example_mark')) return { status: 'ok', shown: [{label: 'Noir', coef: 0.4}] };
    if (url.endsWith('adjust_features')) { n++; return { status: 'success', recommendations: recs(20, 500), iteration: 3, example_shown: [] }; }
    if (url.endsWith('remove_example_mark')) { hist = []; return { status: 'ok', removed: true, click_history: [], shown: [] }; }
    return { status: 'ok' };
  });
  await tick(30);
  p.qa('.mark-more')[0].click(); p.qa('.mark-less')[2].click(); await tick();
  console.log('C marks: status', p.st().status, '| count line:', p.q('#example-marks-count').textContent);
  p.q('#apply-btn').click(); await tick(60);
  console.log('C after update: hist count', p.st().histCount, '| rows', p.qa('#prev-adjustments-body .prev-mark').length, '| marks cleared', p.qa('.mark-btn.active').length, '| line:', p.q('#example-marks-count').textContent, '| step', p.st().step);
  p.q('#prev-adjustments').open = true;
  const rm = p.qa('#prev-adjustments-body .prev-remove'); console.log('C remove buttons', rm.length);
  rm[0].click(); await tick(30);
  console.log('C after remove: rows', p.qa('#prev-adjustments-body .prev-mark').length, '| status', p.st().status, '| call', JSON.stringify(p.calls.filter(c => c.url.endsWith('remove_example_mark')).map(c => c.body)));
  console.log('C errors', p.errors);

  // T: apply text, update, chip, remove chip
  p = load('T_list2_steer.html', (url, body) => {
    if (url.endsWith('parse_text_steering')) return { status: 'ok', adjustments: {}, features: [], segments: [], text_bridge_shown: [{label: 'Noir', coef: 0.5}], requests: { active: [], acting: [{key: 'k1', query: 'more noir', sign: 1, count: 1, new: true}], draft_text: 'more noir', shown: [{label: 'Noir', coef: 0.5}] } };
    if (url.endsWith('adjust_features')) return { status: 'success', recommendations: recs(20, 500), iteration: 3, text_requests: { active: [{key: 'k1', query: 'more noir', sign: 1, count: 1}], acting: [{key: 'k1', query: 'more noir', sign: 1, count: 1}], draft_text: '', shown: [] } };
    if (url.endsWith('remove_text_clause')) return { status: 'ok', requests: { active: [{key: 'k1', query: 'more noir', sign: 1, count: 1}], acting: [], draft_text: '', shown: [] } };
    return { status: 'ok' };
  });
  await tick(30);
  p.q('#text-input').value = 'more noir'; p.q('#text-input').dispatchEvent(new p.w.Event('input'));
  console.log('T counter:', p.q('#text-input-counter').textContent, '| status', p.st().status);
  p.q('#parse-text-btn').click(); await tick(30);
  console.log('T after Apply: status', p.st().status, '| chips', p.qa('#prev-adjustments-body .text-request-chip').length, 'histCount', p.st().histCount, '| bars', p.qa('#detected-tags-container .text-bridge-row').length);
  p.q('#apply-btn').click(); await tick(60);
  console.log('T after update: status', p.st().status, '| chips', p.qa('#prev-adjustments-body .text-request-chip').length, '| box', JSON.stringify(p.q('#text-input').value), '| step', p.st().step);
  p.q('#prev-adjustments').open = true;
  p.q('#prev-adjustments-body .text-request-remove').click(); await tick(30);
  console.log('T after chip x: chips', p.qa('#prev-adjustments-body .text-request-chip').length, '| status', p.st().status);
  console.log('T errors', p.errors);

  // S: move, update, history edit, remove, undo, reset
  p = load('S_list2_steer.html', (url, body) => {
    if (url.endsWith('adjust_features')) return { status: 'success', recommendations: recs(20, 500), iteration: 3, updated_features: feats() };
    return { status: 'ok' };
  });
  await tick(30);
  const mv = (id, v) => { const s = p.q('#slider-' + id); s.value = v; s.dispatchEvent(new p.w.Event('input')); s.dispatchEvent(new p.w.Event('change')); };
  mv('cluster_2', 350); mv('cluster_5', 50);
  console.log('S moved: status', p.st().status, '| word', p.q('#slider-card-cluster_2').dataset.word, '| valuetext', p.q('#slider-cluster_2').getAttribute('aria-valuetext'), '| undo disabled', p.q('#undo-btn').disabled);
  p.q('#apply-btn').click(); await tick(60);
  console.log('S after update: histCount', p.st().histCount, '| grid tiles', p.qa('#sliders-container .slider-card').length, '| hist tiles', p.qa('#prev-adjustments-body .slider-card').length, '| dup ids', p.qa('[id^=slider-card-]').length - new Set(p.qa('[id^=slider-card-]').map(e => e.id)).size);
  const upd = p.calls.find(c => c.url.endsWith('adjust_features')).body; console.log('   payload adjustments', JSON.stringify(upd.adjustments), 'excluded', JSON.stringify(upd.excluded_movies));
  p.qa('.rec-card')[0].click(); await tick(); p.q('#approve-preferences-btn').click(); await tick();
  p.q('#prev-adjustments').open = true;
  const hs = p.q('#prev-adjustments-body #slider-cluster_2'); hs.value = 400; hs.dispatchEvent(new p.w.Event('input')); hs.dispatchEvent(new p.w.Event('change')); await tick();
  console.log('S hist edit: status', p.st().status);
  p.q('#prev-adjustments-body [data-remove-slider="cluster_5"]').click(); await tick();
  console.log('S hist remove: status', p.st().status, '| events', JSON.stringify(p.calls.filter(c => c.url.endsWith('log_ui_event') ).map(c => [c.body && c.body.action, c.body && c.body.trigger])));
  p.q('#undo-btn').click(); await tick(); console.log('S undo: status', p.st().status);
  p.q('#reset-all-btn').click(); await tick(); console.log('S reset: status', p.st().status, 'hist', p.st().histCount, 'rows', p.qa('#prev-adjustments-body .prev-row').length, 'step', p.st().step);
  console.log('S errors', p.errors);
  process.exit(0);
})();
