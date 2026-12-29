// The fixes of the review round: cumulative selection and the ticks of the list, reload, Reset, the place of a slider edit, skip link.
const { load, tick, recs, update } = require('./lib.js');
const feats = () => Array.from({length: 16}, (_, i) => ({id: 'cluster_' + (i + 1), label: 'Concept ' + (i + 1), description: '', movie_count: 1}));
const ok = (name, cond, extra = '') => console.log((cond ? 'PASS ' : 'FAIL ') + name + (extra ? '  ' + extra : ''));
(async () => {
  // 1 reload in the select step of list 2: the earlier picks come back and are sent; the ticks of the list are only its own
  let p = load('S_reload_l2_select.html');
  await tick(30);
  p.qa('.rec-card')[2].click(); await tick();   // movie 103
  p.q('#approve-preferences-btn').click(); await tick();
  const a = p.calls.find(c => c.url.endsWith('approve_preferences')).body;
  ok('approve: cumulative liked_movies', JSON.stringify(a.liked_movies.sort((x,y)=>x-y)) === JSON.stringify([3, 4, 103, 105]), JSON.stringify(a.liked_movies));
  ok('approve: selected_on_list is this list only', JSON.stringify(a.selected_on_list.sort((x,y)=>x-y)) === JSON.stringify([103, 105]), JSON.stringify(a.selected_on_list));
  // 2 on list 2 without a reload: list 1's pick is sent cumulative, the ticks of list 2 only
  let n = 0;
  p = load('S_list1.html', (u) => u.endsWith('adjust_features') ? { status: 'success', recommendations: recs(20, 200), iteration: 2, updated_features: feats() } : { status: 'ok' });
  await tick(20);
  p.qa('.rec-card')[1].click(); p.q('#approve-preferences-btn').click(); await tick();
  await update(p);   // nothing is changed: the page asks, then updates
  p.qa('.rec-card')[3].click(); await tick(); p.q('#approve-preferences-btn').click(); await tick();
  const ap = p.calls.filter(c => c.url.endsWith('approve_preferences')).map(c => c.body);
  ok('list 1 approve', ap[0].selected_on_list.length === 1 && ap[0].liked_movies.length === 1);
  ok('list 2 approve: cumulative 2, on list 1', ap[1].liked_movies.length === 2 && ap[1].selected_on_list.length === 1, JSON.stringify(ap[1]));
  // 3 movie-feedback carries the round the click was made on
  const fb = p.calls.filter(c => c.url.endsWith('log_movie_feedback')).map(c => c.body.iteration);
  ok('movie-feedback iteration', JSON.stringify(fb) === JSON.stringify([1, 2]), JSON.stringify(fb));
  // 4 S: the edit of an earlier adjustment in the history is logged with place history, a move in the grid with grid
  p = load('S_l2_steer.html' in {} ? '' : 'S_list2_steer.html', (u) => u.endsWith('adjust_features') ? { status: 'success', recommendations: recs(20, 400), iteration: 3, updated_features: feats() } : { status: 'ok' });
  await tick(30);
  const mv = (id, v) => { const s = p.q('#slider-' + id); s.value = v; s.dispatchEvent(new p.w.Event('input')); s.dispatchEvent(new p.w.Event('change')); };
  mv('cluster_2', 350);
  p.q('#apply-btn').click(); await tick(60);
  p.qa('.rec-card')[0].click(); await tick(); p.q('#approve-preferences-btn').click(); await tick();
  p.q('#prev-adjustments').open = true;
  p.q('#prev-adjustments-body .prev-remove').click(); await tick(40);
  const ev = p.calls.filter(c => c.url.endsWith('log_ui_event') || (c.body && c.body.event_type) ).map(c => c.body).filter(b => b && b.action === 'slider-change');
  ok('slider-change place grid then history', ev.length >= 2 && ev[0].place === 'grid' && ev[ev.length - 1].place === 'history' && ev[ev.length - 1].trigger === 'remove', JSON.stringify(ev.map(e => [e.place, e.trigger])));
  // 5 Reset: failed POST says so
  p = load('S_list2_steer.html', (u) => u.endsWith('reset_steering') ? { __http: 500, body: {} } : { status: 'ok' });
  await tick(30);
  p.q('#reset-all-btn').disabled = false; p.q('#reset-all-btn').click(); await tick(40);
  const toasts = p.qa('.toast-msg').map(t => t.textContent);
  ok('reset failure is told', toasts.some(t => /Could not reset/.test(t)) && !toasts.some(t => /All controls were reset/.test(t)), JSON.stringify(toasts));
  p = load('S_list2_steer.html');
  await tick(30);
  p.q('#reset-all-btn').disabled = false; p.q('#reset-all-btn').click(); await tick(40);
  ok('reset success is told', p.qa('.toast-msg').some(t => /All controls were reset/.test(t.textContent)));
  // 6 reset under every_list keeps the ticks; under legacy it takes them back (the earlier page)
  p = load('S_every_l2_steer.html');
  await tick(30);
  const kept = p.qa('.rec-card.selected').length;
  p.q('#reset-all-btn').disabled = false; p.q('#reset-all-btn').click(); await tick(40);
  ok('every_list reset keeps the ticks', kept === 1 && p.qa('.rec-card.selected').length === 1, kept + ' -> ' + p.qa('.rec-card.selected').length);
  p = load('S_legacy_l2_steer.html');
  await tick(30);
  const before = p.qa('.rec-card.selected').length;
  p.q('#reset-all-btn').disabled = false; p.q('#reset-all-btn').click(); await tick(40);
  ok('legacy reset takes the ticks back', before === 1 && p.qa('.rec-card.selected').length === 0, before + ' -> ' + p.qa('.rec-card.selected').length);
  // 7 skip link goes to the main button in the select step, to the control in the steer step
  p = load('S_list1.html'); await tick(20);
  Object.defineProperty(p.w.HTMLElement.prototype, 'offsetParent', { get() { return this.ownerDocument.body; } });   // jsdom has no layout
  p.q('#skip-to-steering').click(); await tick();
  ok('skip link in select: Continue has focus', p.d.activeElement && p.d.activeElement.id === 'approve-preferences-btn', p.d.activeElement && p.d.activeElement.id);
  // 8 a failing draw leaves the page in the new list's state
  p = load('S_list2_steer.html', (u) => u.endsWith('adjust_features') ? { status: 'success', recommendations: recs(20, 600), iteration: 3, updated_features: feats() } : { status: 'ok' });
  await tick(30);
  p.w.renderPrevAdjustments = undefined;
  mv2 = (id, v) => { const s = p.q('#slider-' + id); s.value = v; s.dispatchEvent(new p.w.Event('input')); s.dispatchEvent(new p.w.Event('change')); };
  mv2('cluster_3', 300);
  p.q('#apply-btn').click(); await tick(60);
  ok('after the list: select step (state set before the draw)', p.q('#steer-app').dataset.step === 'select', p.q('#steer-app').dataset.step);
  console.log('script errors (the one from check 8 is injected on purpose):', JSON.stringify(p.errors.slice(0, 2)));
  process.exit(0);
})();
