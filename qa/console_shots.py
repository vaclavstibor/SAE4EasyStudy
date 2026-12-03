#!/usr/bin/env python3
"""Pictures and probes of the console steering page, in-process (stubbed recommender; no torch, no server, no network).

One condition (S, T or C) is walked through the REAL flow (join, consent, elicitation, goal, round 1 .. final list) and, at each
state, the window is resized to every requested size, a probe (qa/console_probe.js) is evaluated and a picture of the window is
taken.  The study's skin is set through the real create route (config key "steering_theme"), never through the page.

  python qa/console_shots.py --cond S --skin light --out DIR [--windows 1366x650,1920x950] [--states r1-start,...]
         [--extras] [--probe FILE] [--dpr 2] [--no-pictures]

  --cond all        S, T and C one after the other
  --states          the eight states of the mock-up (default) or any of the names in EIGHT; with --extras only the states
                    the mock-up does not have are taken (names start with x- , s- or t- ; see EXTRAS)
  --probe FILE      JS evaluated at every shot (default: console_probe.js beside this file when --probe given without a value is not
                    supported; pass the path); the results go to DIR/<COND>_<skin>_log.json under "probe"

Picture names: <COND>_<state>_<W>x<H>.png (the names of the mock-up's pictures in design/stage2/shots_<skin>/).
Run it from a scratch folder (cinemagoer leaves a database file in the working directory) and, on a small machine, under flock.
Importable: drive(...) returns {"console": [...], "app_errors": [...], "probe": {...}}.
"""
import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

EIGHT = ["r1-start", "r1-changes-waiting", "r2-locked", "r2-confirmed-changes-waiting", "r2-finish-confirm",
         "r3-confirmed-idle", "final-list-selecting", "part-complete"]
# states the mock-up does not have (plan C2), taken at 1366x650 in the light skin by default
EXTRAS = {
    "all": ["x-loading", "x-error", "x-reload-r2", "x-no-change-strip"],
    "T": ["t-reading", "t-nomatch", "t-many-chips"],
    "S": ["s-search-results", "s-search-empty"],
}
ORDER = {"S": "s,t,c", "T": "t,s,c", "C": "c,s,t"}
CHIPS = [{"key": "k%d" % i, "sign": 1 if i % 2 == 0 else -1, "query": q, "phrase": q, "count": 2 if i == 1 else 1, "new": i >= 5}
         for i, q in enumerate(["witty dialogue", "slapstick", "road trip movies", "quiet character studies", "heist plots",
                                "cheerful animated adventures", "gritty crime thrillers"])]
ERROR_JSON = {"status": "error", "message": "The recommender is busy. Please try again."}


def load_ui(repo):
    """qa/ui_inprocess.py of this tree (the in-process app, the walk helpers)."""
    spec = importlib.util.spec_from_file_location("ui_inprocess", Path(repo) / "qa" / "ui_inprocess.py")
    ui = importlib.util.module_from_spec(spec)
    sys.modules["ui_inprocess"] = ui
    spec.loader.exec_module(ui)
    return ui


def parse_windows(text):
    return [tuple(int(x) for x in w.split("x")) for w in text.split(",") if w]


GATE_JS = """() => { const hide = document.getElementById('qa-hide-gate'); if (hide) hide.remove(); const o = document.getElementById('resolutionOverlay'); const cs = o && getComputedStyle(o);
  return {gate_shown: !!o && o.classList.contains('show') && cs.display !== 'none', W: innerWidth, H: innerHeight}; }"""
POPOVER_TARGETS_JS = """() => { const cards = Array.from(document.querySelectorAll('.recommendations-scroll .rec-card'));
  const tops = Array.from(new Set(cards.map(c => Math.round(c.getBoundingClientRect().top)))).sort((a, b) => a - b);
  const row = cards.filter(c => Math.round(c.getBoundingClientRect().top) === tops[0]);
  return [row[0], row[row.length - 1]].map(c => { const b = c.querySelector('.rec-poster').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 3]; }); }"""
POPOVER_BOX_JS = """() => { const p = document.getElementById('movie-popover'); if (!p) return null; const cs = getComputedStyle(p);
  if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) return null;
  const b = p.getBoundingClientRect(); return {l: b.left, t: b.top, r: b.right, b: b.bottom, w: innerWidth, h: innerHeight}; }"""


def drive(repo, cond, skin, out, windows, states=None, probe_js=None, extras=False, dpr=1, pictures=True, probe_first=False,
          popover=False, below=(), log=print):
    """popover: also hover the first and last card of a row and record the box of the plot popover under probe["popover"].
    below: windows (w, h) below the study's minimum; there the gate is NOT hidden and only {gate_shown} is recorded."""
    from playwright.sync_api import sync_playwright

    R = Path(repo).resolve()
    ui = load_ui(R)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="console_shots_"))
    conf = json.loads((R / "qa/configs/study_s_t_c.json").read_text())
    conf["steering_theme"] = skin
    cpath = work / "conf.json"
    cpath.write_text(json.dumps(conf))
    app = ui.build_app(work, cpath)
    ui.fix_block_order(ORDER[cond], cpath)
    guid, _ = ui.create_study(app, cpath)
    errors, console, results = [], [], {}
    want = set(states or [])
    if extras:
        wanted_all = EXTRAS["all"] + EXTRAS.get(cond, [])
        want = want or set(wanted_all)

    def is_wanted(name):
        if extras:
            return name in want
        return (not want) or name in want

    def shoot(page, state):
        if not is_wanted(state):
            return
        for (w, h) in list(windows) + list(below):
            page.set_viewport_size({"width": w, "height": h})
            page.wait_for_timeout(350)
            if (w, h) in below:
                results["%s_%dx%d" % (state, w, h)] = page.evaluate(GATE_JS)
                continue
            page.mouse.move(0, 0)
            page.evaluate("() => document.activeElement && document.activeElement.blur && document.activeElement.blur()")
            # the resolution gate of the study shows below its minimum window; pictures and probes look at the page behind it
            page.evaluate("""() => { let s = document.getElementById('qa-hide-gate'); if (!s) { s = document.createElement('style');
                s.id = 'qa-hide-gate'; s.textContent = '#resolutionOverlay{display:none !important}'; document.head.appendChild(s); } }""")
            key = "%s_%dx%d" % (state, w, h)
            if probe_js and probe_first:
                results[key] = page.evaluate(probe_js)
            if pictures:
                page.screenshot(path=str(out / ("%s_%s_%dx%d.png" % (cond, state, w, h))), animations="disabled")
            if probe_js and not probe_first:
                results[key] = page.evaluate(probe_js)
            if popover and probe_js and (popover is True or state in popover):
                pops = []
                for (x, y) in page.evaluate(POPOVER_TARGETS_JS):
                    page.mouse.move(x, y)
                    page.wait_for_timeout(600)
                    pops.append(page.evaluate(POPOVER_BOX_JS))
                    page.mouse.move(0, 0)
                    page.wait_for_timeout(150)
                results[key]["popover"] = pops
        page.set_viewport_size({"width": 1440, "height": 900})
        log("[shots] %s %s %s" % (cond, skin, state))

    def settle(page, ms=500):
        try:
            page.wait_for_load_state("networkidle", timeout=6000)
        except Exception:
            pass
        page.wait_for_timeout(ms)

    def click(page, sel, **kw):
        try:
            page.click(sel, timeout=3000, **kw)
        except Exception:
            page.dispatch_event(sel, "click")

    def get_recs(page):
        with page.expect_response(lambda r: "/adjust-features" in r.url, timeout=60000):
            click(page, "#apply-btn")
        page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=60000)
        page.wait_for_timeout(700)

    def approve(page):
        with page.expect_response(lambda r: "/approve-preferences" in r.url):
            click(page, "#approve-preferences-btn")
        page.wait_for_timeout(500)

    def select(page, n):
        for _ in range(n):
            page.locator(".recommendations-scroll .rec-card:not(.selected)").first.click(timeout=4000)
            page.wait_for_timeout(150)

    def steer(page, k):
        if cond == "S":
            sl = page.locator("#sliders-container input.slider-control")
            for idx, key, pr in ((0, "ArrowRight", 12), (1, "ArrowLeft", 8)) if k == 1 else ((3, "ArrowRight", 6),):
                s = sl.nth(idx)
                s.focus()
                for _ in range(pr):
                    s.press(key)
        elif cond == "T":
            page.fill("#text-input", "a bit more drama, no horror at all" if k == 1 else "more comedy")
            with page.expect_response(lambda r: "/parse-text-steering" in r.url):
                click(page, "#parse-text-btn")
            page.wait_for_timeout(600)
        else:
            free = [i for i, s in enumerate(page.evaluate(
                "() => Array.from(document.querySelectorAll('.recommendations-scroll .rec-card')).map(c => c.classList.contains('selected'))")) if not s]
            for i, which in zip(free[3:6] if k == 2 else free[:3], (".mark-more", ".mark-more", ".mark-less")):
                with page.expect_response(lambda r: "/example-mark" in r.url):
                    page.locator(".recommendations-scroll .rec-card").nth(i).locator(which).click(force=True)
                page.wait_for_timeout(250)
        page.wait_for_timeout(300)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=dpr)
        ctx.route(ui.ORIGIN + "/**", ui.InProcess(app, errors))
        page = ctx.new_page()
        page.on("console", lambda m: console.append({"type": m.type, "text": m.text[:300]}) if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: console.append({"type": "pageerror", "text": str(e)[:300]}))
        try:
            page.goto(ui.ORIGIN + "/sae_steering/join?guid=%s" % guid, wait_until="commit")
            page.wait_for_selector("#startStudyButton")
            settle(page)
            page.check("#consentCheckbox")
            page.click("#startStudyButton")
            page.wait_for_url(lambda u: "/preference-elicitation" in u, timeout=60000)
            page.wait_for_function("() => document.querySelectorAll('.movie-card').length >= 5", timeout=60000)
            settle(page, 800)
            cards = page.locator(".movie-card")
            for i in (0, 3, 5, 7, 9):
                cards.nth(i).click()
                page.wait_for_timeout(120)
            page.click("button[name=finish_elicitation]")
            page.wait_for_url(lambda u: "/sae_steering/goal" in u or "/sae_steering/steering" in u, timeout=60000)
            ui.arrive(page)
            if "/sae_steering/goal" in page.url:
                page.wait_for_selector("#goal")
                page.fill("#goal", ui.GOAL)
                with page.expect_navigation(wait_until="commit"):
                    page.click("#goalSubmit")
                ui.arrive(page)
            page.wait_for_selector(".rec-card", timeout=60000)
            settle(page)
            if extras:
                walk_extras(page, cond, shoot, settle, click, get_recs, approve, select, steer)
            else:
                shoot(page, "r1-start")
                steer(page, 1)
                shoot(page, "r1-changes-waiting")
                get_recs(page)
                settle(page, 300)
                shoot(page, "r2-locked")
                select(page, 2)
                approve(page)
                steer(page, 2)
                shoot(page, "r2-confirmed-changes-waiting")
                click(page, "#finish-early-btn")
                page.wait_for_timeout(400)
                shoot(page, "r2-finish-confirm")
                click(page, "#finish-no-btn")
                page.wait_for_timeout(300)
                get_recs(page)
                settle(page, 300)
                select(page, 1)
                approve(page)
                shoot(page, "r3-confirmed-idle")
                get_recs(page)
                settle(page, 300)
                shoot(page, "final-list-selecting")
                select(page, 2)
                approve(page)
                page.wait_for_selector("#steering-lock-message.visible", timeout=10000)
                shoot(page, "part-complete")
        except Exception as exc:  # the walk stops here; what was taken is kept
            log("[shots] FAILED: %s %s" % (type(exc).__name__, str(exc)[:400]))
            results["FAILED"] = "%s %s" % (type(exc).__name__, str(exc)[:400])
            try:
                page.screenshot(path=str(out / ("%s_FAIL.png" % cond)))
            except Exception:
                pass
        browser.close()
    res = {"console": console, "app_errors": errors, "probe": results}
    (out / ("%s_%s_log.json" % (cond, skin))).write_text(json.dumps(res, indent=1))
    cache = R / "server" / "cache" / "sae_steering" / guid
    if cache.is_dir():
        shutil.rmtree(cache)
    log("[shots] done %s %s: console=%d app_errors=%d" % (cond, skin, len(console), len(errors)))
    return res


def walk_extras(page, cond, shoot, settle, click, get_recs, approve, select, steer):
    """The states the mock-up does not show (plan C2), in an order that needs one walk."""
    if cond == "T":
        page.evaluate("() => setTextReading(true)")
        shoot(page, "t-reading")
        page.evaluate("() => setTextReading(false)")
        page.fill("#text-input", "qzxv wqpl")
        page.route("**/parse-text-steering", lambda route: route.fulfill(
            status=200, content_type="application/json", body=json.dumps({"status": "no-match", "message": "Nothing matched."})))
        with page.expect_response(lambda r: "/parse-text-steering" in r.url):
            click(page, "#parse-text-btn")
        page.wait_for_timeout(500)
        shoot(page, "t-nomatch")
        page.unroute("**/parse-text-steering")
        page.fill("#text-input", "")
        page.evaluate("(c) => { reqState.acting = c; renderRequestsInForce(); }", CHIPS)
        page.wait_for_timeout(300)
        shoot(page, "t-many-chips")
        page.evaluate("() => { reqState.acting = []; renderRequestsInForce(); }")
    if cond == "S":
        def search(q):
            page.fill("#feature-search-input", q)
            click(page, "#feature-search-btn")
            page.wait_for_timeout(400)
        search("war")
        shoot(page, "s-search-results")
        search("zzqq")
        shoot(page, "s-search-empty")
        click(page, "#feature-search-back")
        page.wait_for_timeout(300)
    steer(page, 1)
    # loading: the overlay as the page opens it while a request runs (the stub answers at once, so it is opened by hand)
    page.evaluate("() => { document.body.classList.add('is-busy'); document.getElementById('loading-overlay').classList.remove('hidden'); }")
    shoot(page, "x-loading")
    page.evaluate("() => { document.getElementById('loading-overlay').classList.add('hidden'); document.body.classList.remove('is-busy'); }")
    # an error on a list request: the answer is routed to a 500
    page.route("**/adjust-features", lambda route: route.fulfill(status=500, content_type="application/json", body=json.dumps(ERROR_JSON)))
    try:
        with page.expect_response(lambda r: "/adjust-features" in r.url):
            click(page, "#apply-btn")
        page.wait_for_timeout(600)
        shoot(page, "x-error")
    finally:
        page.unroute("**/adjust-features")
    page.evaluate("() => document.querySelectorAll('.toast-msg').forEach(e => e.remove())")
    page.wait_for_timeout(200)
    get_recs(page)
    settle(page, 300)
    page.reload()   # a reload in round 2 (the page shows the fresh list; the selection step is still open)
    settle(page, 600)
    shoot(page, "x-reload-r2")
    select(page, 2)
    approve(page)
    # round 3 without a change: the strip carries the preregistered sentence ("nothing was changed in this round ...")
    if cond == "T":
        page.fill("#text-input", "")
    get_recs(page)
    settle(page, 400)
    shoot(page, "x-no-change-strip")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--cond", default="all")
    ap.add_argument("--skin", default="light", choices=("light", "dark"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", default="1920x950,1536x730,1440x900,1366x650,1280x600")
    ap.add_argument("--below", default="", help="windows below the study's minimum: only the gate is looked at there")
    ap.add_argument("--states", default="")
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--probe", default="")
    ap.add_argument("--probe-first", action="store_true")
    ap.add_argument("--popover", default="", nargs="?", const="all", help="also hover the first and last card of a row (needs --probe); optionally the states to do it in, comma separated")
    ap.add_argument("--dpr", type=float, default=1)
    ap.add_argument("--no-pictures", action="store_true")
    a = ap.parse_args(argv)
    if a.cond == "all":
        # one app per process (the session table of the app cannot be declared twice), so each condition is its own process
        import subprocess
        raw = list(argv if argv is not None else sys.argv[1:])
        if "--cond" in raw:
            k = raw.index("--cond")
            del raw[k:k + 2]
        bad = 0
        for cond in "STC":
            bad += subprocess.call([sys.executable, str(Path(__file__).resolve())] + raw + ["--cond", cond]) != 0
        return 1 if bad else 0
    probe_js = Path(a.probe).read_text() if a.probe else None
    r = drive(a.repo, a.cond, a.skin, a.out, parse_windows(a.windows), [s for s in a.states.split(",") if s], probe_js,
              a.extras, a.dpr, not a.no_pictures, a.probe_first, (True if a.popover == "all" else set(a.popover.split(",")) if a.popover else False), parse_windows(a.below))
    expected = lambda c: not (c["type"] == "error" and "status of 500" in c["text"] and a.extras)   # the routed 500 of x-error
    return 1 if (r["probe"].get("FAILED") or r["app_errors"] or any(c["type"] in ("error", "pageerror") and expected(c) for c in r["console"])) else 0


if __name__ == "__main__":
    sys.exit(main())
