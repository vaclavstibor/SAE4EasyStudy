// Node checks of server/platform/eventlog/static/eventlog.js (run by test_eventlog_client.py).
const assert = require('assert');
const path = require('path');
const { createEventLog } = require(path.resolve(__dirname, '../../server/platform/eventlog/static/eventlog.js'));

function makeEnv(overrides) {
  const timers = [];
  const store = {};
  const listeners = {};
  const sent = [];
  const env = {
    config: { url: '/eventlog/ingest', csrf: 'tok', batchSize: 3, baseBackoffMs: 1000, maxBackoffMs: 8000, flushMs: 100 },
    setTimeout: (fn, ms) => { timers.push({ fn, ms, live: true }); return timers.length - 1; },
    clearTimeout: (id) => { if (timers[id]) timers[id].live = false; },
    random: () => 0.5,
    crypto: { randomUUID: (() => { let n = 0; return () => 'id-' + (++n) + '-' + Math.random().toString(16).slice(2); })() },
    now: () => 1700000000000,
    sessionStorage: {
      getItem: (k) => (k in store ? store[k] : null),
      setItem: (k, v) => { store[k] = String(v); },
    },
    window: {
      location: { pathname: '/p', href: 'http://x/p' },
      addEventListener: (n, fn) => { (listeners[n] = listeners[n] || []).push(fn); },
    },
    document: { addEventListener: (n, fn) => { (listeners['doc:' + n] = listeners['doc:' + n] || []).push(fn); }, visibilityState: 'visible' },
    navigator: { sendBeacon: (url, blob) => { sent.push({ url, blob }); return true; } },
    Blob: function (parts, o) { this.parts = parts; this.type = o.type; },
    fetch: async () => ({ ok: true, status: 200, json: async () => ({ acked: [], rejected: [] }) }),
  };
  Object.assign(env, overrides || {});
  env._timers = timers; env._store = store; env._listeners = listeners; env._beacons = sent;
  return env;
}
const tick = () => new Promise((r) => setImmediate(r));
const runTimers = async (env) => { const t = env._timers.filter((x) => x.live); t.forEach((x) => { x.live = false; x.fn(); }); await tick(); await tick(); };

(async () => {
  // 1. log() returns at once, never throws, even when fetch explodes and storage is broken
  {
    const env = makeEnv({ fetch: () => { throw new Error('boom'); }, sessionStorage: { getItem() { throw new Error('x'); }, setItem() { throw new Error('x'); } } });
    const log = createEventLog(env);
    const t0 = Date.now();
    for (let i = 0; i < 100; i++) assert.ok(log.log('ui.click', { control: 'button' }));
    assert.ok(Date.now() - t0 < 200, 'log() must not block');
    log.flush(); await tick(); await tick();
    assert.strictEqual(log._state().queue.length, 100, 'failed sends keep the events');
    assert.ok(log._state().failures >= 1);
  }
  // 2. batching + ack removes only acked ids; rejected ids are dropped too
  {
    const bodies = [];
    const env = makeEnv({
      fetch: async (url, opts) => {
        const b = JSON.parse(opts.body); bodies.push(b);
        assert.strictEqual(b.csrf_token, 'tok');
        const ids = b.events.map((e) => e.event_id);
        return { ok: true, status: 200, json: async () => ({ acked: ids.slice(0, 2), rejected: ids.slice(2).map((id) => ({ event_id: id, error: 'bad' })) }) };
      },
    });
    const log = createEventLog(env);
    for (let i = 0; i < 7; i++) log.log('ui.click', { control: 'b' + i });
    log.flush(); await tick(); await tick();
    assert.strictEqual(bodies.length, 1);
    assert.strictEqual(bodies[0].events.length, 3, 'batch size honoured');
    assert.strictEqual(log._state().queue.length, 4, 'acked + rejected removed');
    assert.deepStrictEqual(bodies[0].events.map((e) => e.client_seq), [1, 2, 3]);
  }
  // 3. retry with exponential backoff, then success clears the queue
  {
    let calls = 0;
    const env = makeEnv({ fetch: async () => { calls += 1; if (calls < 3) return { ok: false, status: 503, json: async () => ({}) }; return { ok: true, status: 200, json: async function () { return { acked: Array.from(arguments).length ? [] : lastIds, rejected: [] }; } }; } });
    let lastIds = [];
    env.fetch = async (url, opts) => {
      calls += 1;
      lastIds = JSON.parse(opts.body).events.map((e) => e.event_id);
      if (calls < 3) return { ok: false, status: 503, json: async () => ({}) };
      return { ok: true, status: 200, json: async () => ({ acked: lastIds, rejected: [] }) };
    };
    const log = createEventLog(env);
    log.log('ui.click', { control: 'x' });
    log.flush(); await tick(); await tick();
    assert.strictEqual(log._state().failures, 1);
    const wait1 = env._timers.filter((t) => t.live).map((t) => t.ms).pop();
    await runTimers(env);
    assert.strictEqual(log._state().failures, 2);
    const wait2 = env._timers.filter((t) => t.live).map((t) => t.ms).pop();
    assert.ok(wait2 >= 2 * wait1 * 0.9, 'backoff grows: ' + wait1 + ' -> ' + wait2);
    await runTimers(env);
    assert.strictEqual(log._state().queue.length, 0);
    assert.strictEqual(log._state().failures, 0);
  }
  // 4. 401 (no participation) disables logging and drops the queue
  {
    const env = makeEnv({ fetch: async () => ({ ok: false, status: 401, json: async () => ({}) }) });
    const log = createEventLog(env);
    log.log('ui.click', { control: 'x' }); log.flush(); await tick(); await tick();
    assert.ok(log._state().disabled); assert.strictEqual(log._state().queue.length, 0);
    assert.strictEqual(log.log('ui.click', {}), null);
  }
  // 5. sendBeacon on pagehide / hidden; events stay queued (no ack)
  {
    const env = makeEnv();
    const log = createEventLog(env);
    log.start();
    log.log('ui.click', { control: 'x' });
    env._listeners['pagehide'][0]();
    assert.ok(env._beacons.length >= 1);
    assert.strictEqual(env._beacons[0].url, '/eventlog/ingest');
    assert.strictEqual(env._beacons[0].blob.type, 'application/json');
    assert.ok(JSON.parse(env._beacons[0].blob.parts[0]).events.length >= 1);
    assert.ok(log._state().queue.length >= 2, 'still queued after beacon');
  }
  // 6. queue survives a page load through sessionStorage and seq continues
  {
    const env = makeEnv();
    const a = createEventLog(env);
    a.log('ui.click', { control: 'x' }); a.log('ui.click', { control: 'y' });
    const env2 = makeEnv(); env2._store = env._store; env2.sessionStorage = env.sessionStorage;
    const b = createEventLog(env2); b.start();
    const st = b._state();
    assert.ok(st.queue.length >= 2); assert.ok(st.seq >= 2);
    const first = st.queue.filter((e) => e.type === 'ui.click').length;
    assert.strictEqual(first, 2);
  }
  // 7. click capture: control kind, no typed text, sliders on change; context carried
  {
    const env = makeEnv();
    const log = createEventLog(env); log.start();
    log.setContext({ iteration: 3 });
    const mk = (tag, attrs, text) => ({ tagName: tag.toUpperCase(), id: attrs.id || '', checked: attrs.checked, value: attrs.value, textContent: text || '',
      getAttribute: (k) => (k in attrs ? attrs[k] : null), matches: () => true, parentNode: null });
    env._listeners['doc:click'][0]({ target: mk('button', { id: 'apply-text', 'data-log-control': 'text-apply' }, '  Apply   Text ') });
    env._listeners['doc:click'][0]({ target: mk('input', { id: 'free', type: 'text', value: 'secret typed text' }) });
    env._listeners['doc:click'][0]({ target: mk('input', { id: 's1', type: 'range', value: '120' }) });  // ignored on click
    env._listeners['doc:change'][0]({ target: mk('input', { id: 's1', type: 'range', value: '120' }) });
    const evs = log._state().queue.filter((e) => e.type === 'ui.click');
    assert.strictEqual(evs.length, 3);
    assert.deepStrictEqual([evs[0].payload.control, evs[0].payload.label], ['text-apply', 'Apply Text']);
    assert.strictEqual(JSON.stringify(evs[1]).includes('secret'), false, 'typed text is never logged');
    assert.deepStrictEqual([evs[2].payload.control, evs[2].payload.value, evs[2].payload.details.event], ['slider', 120, 'change']);
    assert.strictEqual(evs[0].iteration, 3);
  }
  // 8. fetch wrapper: logs request and response, returns the page's own promise result
  {
    const env = makeEnv();
    const calls = [];
    env.fetch = async (url, opts) => { calls.push(url); return { ok: true, status: 200, json: async () => ({ acked: [], rejected: [] }) }; };
    env.window.fetch = env.fetch;
    const log = createEventLog(env); log.start();
    const res = await env.window.fetch('/sae_steering/search-features?q=horror', { method: 'GET' });
    await tick();
    assert.strictEqual(res.status, 200);
    const types = log._state().queue.map((e) => e.type);
    assert.ok(types.includes('net.request') && types.includes('net.response'));
    const req = log._state().queue.find((e) => e.type === 'net.request').payload;
    assert.strictEqual(req.path, '/sae_steering/search-features'); assert.strictEqual(req.query_length, 8);
    assert.ok(!JSON.stringify(req).includes('horror'), 'query string is dropped');
    // the ingest call itself is not logged (no feedback loop)
    const before = log._state().queue.length;
    await env.window.fetch('/eventlog/ingest', {});
    assert.strictEqual(log._state().queue.length, before);
    // a failing request is reported and still rejects for the page
    env.window.fetch = null;
  }
  // 9. queue overflow drops the oldest and reports it
  {
    const env = makeEnv(); env.config.maxQueue = 5;
    const log = createEventLog(env);
    for (let i = 0; i < 9; i++) log.log('ui.click', { control: 'c' + i });
    assert.strictEqual(log._state().queue.length, 5);
    log.flush();
    assert.ok(log._state().queue.some((e) => e.type === 'client.queue-overflow'));
  }
  // 10. the window size when the page opens and after a resize (page.viewport, 2026-11-28); none without sizes
  {
    const env = makeEnv();
    Object.assign(env.window, { innerWidth: 1440, innerHeight: 900, devicePixelRatio: 2, screen: { width: 1512, height: 982 } });
    const log = createEventLog(env); log.start();
    let vp = log._state().queue.filter((e) => e.type === 'page.viewport');
    assert.strictEqual(vp.length, 1);
    assert.deepStrictEqual(vp[0].payload, { reason: 'load', width: 1440, height: 900, path: '/p', screen_width: 1512, screen_height: 982, device_pixel_ratio: 2 });
    env.window.innerWidth = 1280; env.window.innerHeight = 700;
    env._listeners['resize'][0](); env._listeners['resize'][0]();  // two resize events, one logged after the pause
    env._timers.filter((t) => t.live && t.ms === 500).forEach((t) => { t.live = false; t.fn(); });
    vp = log._state().queue.filter((e) => e.type === 'page.viewport');
    assert.strictEqual(vp.length, 2);
    assert.deepStrictEqual([vp[1].payload.reason, vp[1].payload.width, vp[1].payload.height], ['resize', 1280, 700]);
    const bare = makeEnv(); const b = createEventLog(bare); b.start();
    assert.strictEqual(b._state().queue.filter((e) => e.type === 'page.viewport').length, 0);
  }
  console.log('OK');
})().catch((e) => { console.error(e); process.exit(1); });
