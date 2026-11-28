/*
 * Browser event queue for the study event log.
 *
 * - log(type, payload) only appends to an in-memory queue and returns at once: the page
 *   never waits for logging and an error in here never reaches the page.
 * - Batches go to POST /eventlog/ingest; the answer acks event ids. Unacked events are
 *   retried with exponential backoff (jitter) and kept in sessionStorage across page loads.
 * - On pagehide / hidden the queue is also sent with navigator.sendBeacon. Beacons give no
 *   ack, so those events stay queued and may be sent again: the server stores an event id once.
 * - Records every control click, every request (fetch wrapper), page lifecycle and JS errors.
 */
(function (root) {
  'use strict';

  function createEventLog(env) {
    var cfg = env.config || {};
    var win = env.window, doc = env.document;
    var setTimer = env.setTimeout || setTimeout, clearTimer = env.clearTimeout || clearTimeout;
    var now = env.now || function () { return Date.now(); };
    var rand = env.random || Math.random;
    var storage = null;
    try { storage = env.sessionStorage || null; } catch (e) { storage = null; }

    var BATCH = cfg.batchSize || 50;
    var MAX_QUEUE = cfg.maxQueue || 2000;
    var FLUSH_MS = cfg.flushMs || 1500;
    var BASE_BACKOFF = cfg.baseBackoffMs || 1000;
    var MAX_BACKOFF = cfg.maxBackoffMs || 60000;
    var STORE_KEY = 'studyEventLog.queue.v1';
    var SEQ_KEY = 'studyEventLog.seq.v1';

    var queue = [];
    var seq = 0;
    var context = {};
    var inFlight = false;
    var disabled = false;
    var failures = 0;
    var timer = null;
    var dropped = 0;

    function safe(fn) {
      return function () {
        try { return fn.apply(this, arguments); } catch (e) { /* logging must never break the page */ }
      };
    }

    function uuid() {
      try {
        if (env.crypto && env.crypto.randomUUID) return env.crypto.randomUUID();
      } catch (e) { /* fall through */ }
      var s = '';
      for (var i = 0; i < 32; i++) s += Math.floor(rand() * 16).toString(16);
      return s;
    }

    function load() {
      if (!storage) return;
      try {
        var raw = storage.getItem(STORE_KEY);
        if (raw) queue = JSON.parse(raw) || [];
        seq = parseInt(storage.getItem(SEQ_KEY) || '0', 10) || 0;
      } catch (e) { queue = []; }
    }

    function persist() {
      if (!storage) return;
      try {
        storage.setItem(STORE_KEY, JSON.stringify(queue));
        storage.setItem(SEQ_KEY, String(seq));
      } catch (e) { /* quota or private mode: memory queue still works */ }
    }

    function enqueue(type, payload, extra) {
      if (disabled) return null;
      seq += 1;
      var ev = {
        event_id: uuid(),
        type: type,
        client_ts: new Date(now()).toISOString(),
        client_seq: seq,
        payload: payload || {}
      };
      if (context.approach_index !== undefined) ev.approach_index = context.approach_index;
      if (context.iteration !== undefined) ev.iteration = context.iteration;
      if (extra) { for (var k in extra) ev[k] = extra[k]; }
      queue.push(ev);
      if (queue.length > MAX_QUEUE) {
        var over = queue.length - MAX_QUEUE;
        queue.splice(0, over);
        dropped += over;
      }
      persist();
      schedule(FLUSH_MS);
      return ev.event_id;
    }

    function schedule(ms) {
      if (disabled || timer !== null) return;
      timer = setTimer(function () { timer = null; flush(); }, ms);
    }

    function body(batch) {
      return JSON.stringify({ csrf_token: cfg.csrf, events: batch });
    }

    function remove(ids) {
      var set = {};
      ids.forEach(function (id) { set[id] = true; });
      queue = queue.filter(function (e) { return !set[e.event_id]; });
      persist();
    }

    function onFailure() {
      failures += 1;
      var wait = Math.min(MAX_BACKOFF, BASE_BACKOFF * Math.pow(2, failures - 1));
      wait = Math.round(wait * (0.75 + rand() * 0.5));
      timer = null;
      schedule(wait);
      return wait;
    }

    function flush() {
      if (disabled || inFlight || !queue.length || !cfg.url) return;
      if (dropped) {  // tell the server about events lost to a full queue
        var d = dropped; dropped = 0;
        enqueue('client.queue-overflow', { dropped: d });
      }
      var batch = queue.slice(0, BATCH);
      inFlight = true;
      var ctl = env.AbortController ? new env.AbortController() : null;
      var abortTimer = ctl ? setTimer(function () { ctl.abort(); }, cfg.timeoutMs || 15000) : null;
      var opts = {
        method: 'POST', credentials: 'same-origin', keepalive: true,
        headers: { 'Content-Type': 'application/json' }, body: body(batch)
      };
      if (ctl) opts.signal = ctl.signal;
      var rawFetch = env.rawFetch || env.fetch;
      var p;
      try { p = rawFetch(cfg.url, opts); } catch (e) { p = Promise.reject(e); }
      p.then(function (res) {
        if (abortTimer) clearTimer(abortTimer);
        inFlight = false;
        if (res.status === 401) { disabled = true; queue = []; persist(); return; }
        if (res.status === 429 || res.status >= 500 || (res.status === 413 && batch.length === 1)) {
          if (res.status === 413) { remove([batch[0].event_id]); return; }
          onFailure(); return;
        }
        if (res.status === 413) { BATCH = Math.max(1, Math.floor(batch.length / 2)); schedule(0); return; }
        return res.json().then(function (j) {
          var done = (j.acked || []).concat((j.rejected || []).map(function (r) { return r.event_id; }));
          if (res.ok || res.status === 400) {
            remove(done.length ? done : (res.status === 400 ? batch.map(function (e) { return e.event_id; }) : []));
          }
          failures = 0;
          if (queue.length) schedule(0);
        });
      }).catch(function () {
        if (abortTimer) clearTimer(abortTimer);
        inFlight = false;
        onFailure();
      });
    }

    function beacon() {
      if (disabled || !queue.length || !cfg.url) return false;
      var sent = false;
      try {
        var nav = env.navigator;
        if (nav && nav.sendBeacon) {
          for (var i = 0; i < queue.length; i += BATCH) {
            var chunk = queue.slice(i, i + BATCH);
            var blob = env.Blob ? new env.Blob([body(chunk)], { type: 'application/json' }) : body(chunk);
            sent = nav.sendBeacon(cfg.url, blob) || sent;
          }
        }
      } catch (e) { /* ignore */ }
      persist();  // beacons are not acked: events stay queued until a later ack
      return sent;
    }

    function pathOf(url) {
      try {
        var u = new URL(String(url), (win && win.location && win.location.href) || 'http://localhost/');
        return { path: u.pathname, qlen: u.search ? u.search.length - 1 : 0 };
      } catch (e) { return { path: String(url).split('?')[0], qlen: 0 }; }
    }

    // ---- automatic capture ------------------------------------------------------------

    function controlKind(el) {
      var explicit = el.getAttribute && el.getAttribute('data-log-control');
      if (explicit) return explicit;
      var tag = (el.tagName || '').toLowerCase();
      var type = (el.getAttribute && el.getAttribute('type')) || '';
      if (tag === 'input' && type === 'range') return 'slider';
      if (tag === 'input' && type === 'checkbox') return 'checkbox';
      if (tag === 'input' && type === 'radio') return 'radio';
      if (tag === 'select') return 'select';
      if (tag === 'a') return 'link';
      if (tag === 'button') return 'button';
      return (el.getAttribute && el.getAttribute('role')) || 'element';
    }

    function describe(el, eventName) {
      var tag = (el.tagName || '').toLowerCase();
      var type = (el.getAttribute && el.getAttribute('type')) || '';
      var details = { event: eventName };
      var value;
      if (tag === 'input' && (type === 'range' || type === 'checkbox' || type === 'radio')) {
        value = type === 'checkbox' || type === 'radio' ? !!el.checked : Number(el.value);
      } else if (tag === 'select') {
        value = String(el.value).slice(0, 80);
      }
      // text boxes: never record what was typed here (the server stores what is applied)
      var label = '';
      if (tag !== 'input' && tag !== 'textarea') label = String(el.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 80);
      if (!label && el.getAttribute) label = String(el.getAttribute('aria-label') || el.getAttribute('title') || '').slice(0, 80);
      var payload = { control: controlKind(el), details: details };
      if (el.id) payload.element_id = String(el.id).slice(0, 120);
      if (label) payload.label = label;
      if (value !== undefined) payload.value = value;
      return payload;
    }

    var CONTROL_SELECTOR = 'button, a, input, select, textarea, summary, [role="button"], [data-log-control], .movie-card, .slider-card';

    function closestControl(target) {
      var el = target;
      while (el && el !== doc) {
        if (el.matches && el.matches(CONTROL_SELECTOR)) return el;
        el = el.parentNode;
      }
      return null;
    }

    var onClick = safe(function (e) {
      var el = closestControl(e.target);
      if (!el) return;
      var tag = (el.tagName || '').toLowerCase();
      var type = (el.getAttribute && el.getAttribute('type')) || '';
      if (tag === 'input' && type === 'range') return;  // sliders are logged on change
      enqueue('ui.click', describe(el, 'click'));
    });
    var onChange = safe(function (e) {
      var el = e.target;
      if (!el || !el.getAttribute) return;
      var type = el.getAttribute('type') || '';
      if ((el.tagName || '').toLowerCase() === 'input' && type === 'range') {
        enqueue('ui.click', describe(el, 'change'));
      }
    });

    function wrapFetch() {
      if (!env.fetch || !win) return;
      var orig = env.fetch;
      env.rawFetch = orig;
      win.fetch = function (input, init) {
        var url = (input && input.url) || input;
        if (cfg.url && String(url).indexOf(cfg.url) !== -1) return orig.apply(win, arguments);
        var meta = null, t0 = now();
        try {
          var rid = uuid();
          var pq = pathOf(url);
          meta = { id: rid };
          enqueue('net.request', {
            request_id: rid,
            method: String((init && init.method) || (input && input.method) || 'GET').toUpperCase(),
            path: pq.path,
            query_length: pq.qlen
          });
        } catch (e) { meta = null; }
        var promise = orig.apply(win, arguments);
        if (meta) {
          promise.then(safe(function (res) {
            enqueue('net.response', { request_id: meta.id, status: res.status, ok: !!res.ok, duration_ms: now() - t0 });
          }), safe(function (err) {
            enqueue('net.response', { request_id: meta.id, ok: false, duration_ms: now() - t0, error: String((err && err.name) || 'error').slice(0, 120) });
          }));
        }
        return promise;  // the page gets the original promise, untouched
      };
    }

    function start() {
      load();
      if (queue.length) schedule(FLUSH_MS);
      if (!doc || !win) return;
      doc.addEventListener('click', onClick, true);
      doc.addEventListener('change', onChange, true);
      wrapFetch();
      var path = (win.location && win.location.pathname) || '';
      enqueue('page.lifecycle', { state: 'load', path: path });
      // the window size when the page opens and after a resize (page.viewport; 2026-11-28)
      var viewport = safe(function (reason) {
        if (typeof win.innerWidth !== 'number' || typeof win.innerHeight !== 'number') return;
        var scr = win.screen || {};
        var payload = { reason: reason, width: Math.round(win.innerWidth), height: Math.round(win.innerHeight), path: path };
        if (typeof scr.width === 'number') payload.screen_width = Math.round(scr.width);
        if (typeof scr.height === 'number') payload.screen_height = Math.round(scr.height);
        if (typeof win.devicePixelRatio === 'number') payload.device_pixel_ratio = win.devicePixelRatio;
        enqueue('page.viewport', payload);
      });
      viewport('load');
      var resizeTimer = null;
      win.addEventListener('resize', safe(function () {
        if (resizeTimer) clearTimer(resizeTimer);
        resizeTimer = setTimer(function () { resizeTimer = null; viewport('resize'); }, 500);
      }));
      doc.addEventListener('visibilitychange', safe(function () {
        var state = doc.visibilityState === 'hidden' ? 'hidden' : 'visible';
        enqueue('page.lifecycle', { state: state, path: path });
        if (state === 'hidden') beacon();
      }));
      win.addEventListener('pagehide', safe(function () {
        enqueue('page.lifecycle', { state: 'pagehide', path: path });
        beacon();
      }));
      win.addEventListener('online', safe(function () { enqueue('page.lifecycle', { state: 'online', path: path }); failures = 0; schedule(0); }));
      win.addEventListener('offline', safe(function () { enqueue('page.lifecycle', { state: 'offline', path: path }); }));
      win.addEventListener('error', safe(function (e) {
        enqueue('client.error', {
          message: String(e.message || 'error').slice(0, 500),
          source: String(e.filename || '').slice(0, 300),
          line: typeof e.lineno === 'number' ? e.lineno : undefined,
          col: typeof e.colno === 'number' ? e.colno : undefined
        });
      }));
      win.addEventListener('unhandledrejection', safe(function (e) {
        enqueue('client.error', { message: ('unhandled rejection: ' + String((e.reason && e.reason.message) || e.reason)).slice(0, 500) });
      }));
    }

    return {
      log: safe(function (type, payload, extra) { return enqueue(type, payload, extra); }),
      flush: safe(flush),
      beacon: beacon,
      setContext: function (c) { for (var k in c) context[k] = c[k]; },
      start: safe(start),
      _state: function () { return { queue: queue.slice(), failures: failures, disabled: disabled, inFlight: inFlight, seq: seq }; }
    };
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = { createEventLog: createEventLog };

  if (typeof window !== 'undefined' && typeof document !== 'undefined') {
    var script = document.currentScript;
    var data = (script && script.dataset) || {};
    var log = createEventLog({
      window: window, document: document, fetch: window.fetch ? window.fetch.bind(window) : null,
      navigator: navigator, Blob: window.Blob, AbortController: window.AbortController,
      crypto: window.crypto, sessionStorage: (function () { try { return window.sessionStorage; } catch (e) { return null; } })(),
      config: { url: data.ingestUrl, csrf: data.csrf, page: data.page }
    });
    window.StudyEventLog = log;
    log.start();
  }
})(typeof self !== 'undefined' ? self : this);
