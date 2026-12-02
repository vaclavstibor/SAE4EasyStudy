#!/usr/bin/env python3
"""The slider screen and a concept search for "comedy" under one slider pool, at 1440x900 (in-process, no server, no torch).

    python qa/pool_screens.py --pool not_mixed|units_not_mixed|units_all|all --out DIR --work DIR

Pool A = "not_mixed" (224 concept sliders, the three-way study's), B = "units_not_mixed" (343 single units), C =
"units_all" (1,024 single units). Walks one participant (consent, five movies, the goal) to the first slider page of the
three-way config with only the pool changed (block order s,c,t), then shoots the page, types "comedy" in the search and
shoots the results. Writes <pool>_sliders.png, <pool>_search_comedy.png and <pool>.json (the sliders' labels and ids, the
search results' labels and ids). Run from a scratch folder (cinemagoer leaves a cinemagoer.db in the working directory).
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "qa"))
import ui_inprocess as ui  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--query", default="comedy")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work or tempfile.mkdtemp(prefix="pool_screens_")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    conf = json.loads(ui.CONFIG.read_text(encoding="utf-8"))
    conf["slider_pool"] = a.pool
    config = work / ("study_%s.json" % a.pool)
    config.write_text(json.dumps(conf), encoding="utf-8")
    app = ui.build_app(work, config)
    ui.fix_block_order("s,c,t", config)
    guid, _ = ui.create_study(app, config)
    errors = []
    result = {"pool": a.pool}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        ctx.route(ui.ORIGIN + "/**", ui.InProcess(app, errors))
        page = ctx.new_page()
        page.goto(ui.ORIGIN + "/sae_steering/join?guid=%s" % guid, wait_until="commit")
        page.wait_for_selector("#startStudyButton")
        page.check("#consentCheckbox")
        page.click("#startStudyButton")
        page.wait_for_url(lambda u: "/preference-elicitation" in u, timeout=60000)
        page.wait_for_function("() => document.querySelectorAll('.movie-card').length >= 5", timeout=60000)
        page.wait_for_timeout(800)
        for i in (0, 3, 5, 7, 9):
            page.locator(".movie-card").nth(i).click()
            page.wait_for_timeout(150)
        page.click("button[name=finish_elicitation]")
        page.wait_for_url(lambda u: "/sae_steering/goal" in u or "/sae_steering/steering" in u, timeout=60000)
        ui.arrive(page)
        if "/sae_steering/goal" in page.url:
            page.wait_for_selector("#goal")
            page.fill("#goal", ui.GOAL)
            with page.expect_navigation(wait_until="commit"):
                page.click("#goalSubmit")
            ui.arrive(page)
        page.wait_for_selector("#sliders-container")
        page.wait_for_selector("#feature-search-input")
        page.wait_for_timeout(1200)
        result["condition"] = ui.condition_of(page)
        result["sliders"] = page.evaluate(
            "() => Array.from(document.querySelectorAll('#sliders-container [data-feature-id]')).map(e => "
            "({id: e.getAttribute('data-feature-id'), label: (e.querySelector('.feature-label, .slider-label, label, h4, h5, strong') || e).textContent.trim().split('\\n')[0]}))")
        page.screenshot(path=str(out / ("%s_sliders.png" % a.pool)))
        page.fill("#feature-search-input", a.query)
        page.click("#feature-search-btn")
        page.wait_for_timeout(900)
        result["search_status"] = page.inner_text("#feature-search-status")
        result["search_rows"] = page.evaluate(
            "() => Array.from(document.querySelectorAll('#feature-search-results > *')).map(e => e.textContent.replace(/\\s+/g, ' ').trim().slice(0, 140))")
        page.screenshot(path=str(out / ("%s_search_%s.png" % (a.pool, a.query))))
        browser.close()
    result["app_errors"] = errors
    (out / ("%s.json" % a.pool)).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("[pool_screens] %s: %d sliders, search %r: %s" % (a.pool, len(result["sliders"]), a.query, result["search_status"]))
    import shutil

    cache = (REPO / "server" / "cache" / "sae_steering" / guid).resolve()
    if cache.is_dir():
        shutil.rmtree(cache)


if __name__ == "__main__":
    main()
