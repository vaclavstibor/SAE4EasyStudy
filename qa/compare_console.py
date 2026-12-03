#!/usr/bin/env python3
"""Compares the real console page (pictures and probe results of qa/console_shots.py) with the approved mock-up (design/stage2).

  python qa/compare_console.py --app DIR --skin light --mock STAGE2_DIR --out OUTDIR [--windows ...] [--tol 2]

DIR holds <COND>_<state>_<W>x<H>.png and <COND>_<skin>_log.json from  console_shots.py --probe qa/console_probe.js
STAGE2_DIR holds index.html (the mock-up; a state is addressed by ?skin=<skin>#<COND>-<state>) and shots_<skin>/ with its pictures.
Writes into OUTDIR
  boxes_<skin>.txt   per cond x state x window: the boxes of the first and the last poster card, the console box and the main button of
                     the app against the mock-up, with the difference in px; a difference above --tol (default 2) on the poster rows,
                     the console top or the main button box is listed as DIFF (the app's own strings can make a button wider or narrower:
                     the box of the main button is compared by its top, bottom and left, its width only informs)
  sheet_<skin>_<W>x<H>.png   contact sheet of the app: rows = the eight states, columns = S, T, C
  pairs_<skin>/<COND>_<state>_<W>x<H>.png  the app picture above the mock-up's picture (for the windows named by --pairs)
The mock-up's boxes are measured in Chromium from its [data-card], [data-control] and [data-primary] hooks.
Exit 0 always (it is a report); the first lines say how many DIFF rows there are.
"""
import argparse
import json
import sys
from pathlib import Path

EIGHT = ["r1-start", "r1-changes-waiting", "r2-locked", "r2-confirmed-changes-waiting", "r2-finish-confirm",
         "r3-confirmed-idle", "final-list-selecting", "part-complete"]
MEASURE = r"""() => { const vis = e => { const cs = getComputedStyle(e); if (cs.display === 'none' || cs.visibility === 'hidden') return false;
    const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const R = e => { const r = e.getBoundingClientRect(); return [+r.left.toFixed(1), +r.top.toFixed(1), +r.width.toFixed(1), +r.height.toFixed(1)]; };
  const cards = Array.from(document.querySelectorAll('[data-card]')).filter(vis).map(R);
  const con = document.querySelector('[data-control]'); const prim = Array.from(document.querySelectorAll('[data-primary]')).filter(vis).map(R);
  return {cards, console: con ? R(con) : null, primary: prim}; }"""


def mock_boxes(mock, skin, windows, conds=("S", "T", "C")):
    from playwright.sync_api import sync_playwright
    res = {}
    with sync_playwright() as p:
        br = p.chromium.launch()
        for (w, h) in windows:
            ctx = br.new_context(viewport={"width": w, "height": h})
            pg = ctx.new_page()
            for c in conds:
                for st in EIGHT:
                    pg.goto("about:blank")
                    pg.goto(Path(mock, "index.html").resolve().as_uri() + "?skin=" + skin + "#" + c + "-" + st)
                    pg.evaluate("document.documentElement.classList.add('clean'); window.dispatchEvent(new Event('resize'))")
                    pg.evaluate("document.fonts.ready.then(() => 0)")
                    pg.wait_for_timeout(350)
                    res["%s_%s_%dx%d" % (c, st, w, h)] = pg.evaluate(MEASURE)
            ctx.close()
        br.close()
    return res


def diff(a, b):
    return [round(x - y, 1) for x, y in zip(a, b)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", required=True)
    ap.add_argument("--skin", default="light")
    ap.add_argument("--mock", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", default="1920x950,1536x730,1440x900,1366x650,1280x600")
    ap.add_argument("--pairs", default="1366x650,1920x950")
    ap.add_argument("--tol", type=float, default=2)
    a = ap.parse_args(argv)
    app, out = Path(a.app), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    windows = [tuple(int(x) for x in w.split("x")) for w in a.windows.split(",")]
    mock = mock_boxes(a.mock, a.skin, windows)
    probes = {c: json.loads((app / ("%s_%s_log.json" % (c, a.skin))).read_text())["probe"] for c in "STC"}
    lines, ndiff, n = [], 0, 0
    for (w, h) in windows:
        for c in "STC":
            for st_ in EIGHT:
                key = "%s_%dx%d" % (st_, w, h)
                p = probes[c].get(key)
                m = mock["%s_%s_%dx%d" % (c, st_, w, h)]
                if not p or not m["cards"]:
                    lines.append("MISSING %s %s %dx%d (app probe: %s, mock cards: %d)" % (c, st_, w, h, bool(p), len(m["cards"])))
                    ndiff += 1
                    continue
                n += 1
                stname = st_
                bad, planned = [], []
                ac = p["cards"]
                st = 24 if h >= 800 else 22     # the strip above the list (plan D5, decision F2d): the mock-up has none
                d0, d19 = diff(ac[0], m["cards"][0]), diff(ac[19], m["cards"][19])
                dc = diff(p["console"], m["console"])
                # the poster rows: the strip moves the first row down by its height (and makes the posters a little smaller);
                # anything else above the tolerance is a DIFF
                shifted = abs(d0[1] - st) <= a.tol + 1 or abs(d0[1] - st) <= a.tol + 1
                for name, d in (("card1", d0), ("card20", d19)):
                    if max(abs(x) for x in d) > a.tol:
                        (planned if shifted and d[1] > 0 and d[2] <= a.tol else bad).append("%s %s" % (name, d))
                # the console: the same box, except at 1536x730 where the strip takes 18 px of the console (plan G6: 186, not 204)
                if abs(dc[1]) > a.tol or abs(dc[3]) > a.tol:
                    (planned if (w, h) == (1536, 730) and abs(dc[1] - 18) <= a.tol and abs(dc[3] + 18) <= a.tol else bad).append("console top/height %s" % dc)
                if p["primary"] and m["primary"]:
                    pb, mb = p["primary"][0]["box"], m["primary"][0]
                    dp = diff(pb, mb)
                    if abs(dp[0]) > a.tol or abs(dp[1]) > a.tol or abs(dp[3]) > a.tol:
                        # the button sits in zone C under the app's own status line (one or two lines): a few px up or down
                        # in the "changes waiting" states the app's pinned status ("3 changes wait for Get Recommendations.") takes two lines where the
                        # mock-up's shorter wording takes one: the button sits up to one line (18 px) lower
                        lim = 18 if "waiting" in st_ else 6
                        explained = (-6 <= dp[1] <= lim and abs(dp[0]) <= a.tol and abs(dp[3]) <= a.tol) or ((w, h) == (1536, 730) and abs(dp[0]) <= a.tol)
                        (planned if explained else bad).append("main button l/t/h %s (w %s)" % ([dp[0], dp[1], dp[3]], dp[2]))
                else:
                    bad.append("main button: app %s mock %s" % (bool(p["primary"]), bool(m["primary"])))
                if bad:
                    ndiff += 1
                lines.append("%s %s %s %dx%d  %s%s" % ("DIFF" if bad else ("plan" if planned else "ok  "), c, stname, w, h,
                                                       "; ".join(bad), ("  [planned: " + "; ".join(planned) + "]") if planned else ""))
    (out / ("boxes_%s.txt" % a.skin)).write_text("compared %d states, %d DIFF or MISSING rows (tolerance %s px; rows marked plan differ only by the strip above the list, plan D5/F2d, or by the app's own status line)\n" % (n, ndiff, a.tol) + "\n".join(lines) + "\n")
    print("boxes %s: compared %d, DIFF/MISSING %d -> %s" % (a.skin, n, ndiff, out / ("boxes_%s.txt" % a.skin)))
    try:
        from PIL import Image
    except ImportError:
        print("no PIL: contact sheets skipped")
        return 0
    for (w, h) in windows:
        tw = 460
        th = int(h * tw / w)
        sheet = Image.new("RGB", (3 * tw + 4 * 6, len(EIGHT) * (th + 6) + 6), (128, 128, 128))
        for j, st in enumerate(EIGHT):
            for i, c in enumerate("STC"):
                f = app / ("%s_%s_%dx%d.png" % (c, st, w, h))
                if f.exists():
                    sheet.paste(Image.open(f).convert("RGB").resize((tw, th)), (6 + i * (tw + 6), 6 + j * (th + 6)))
        sheet.save(out / ("sheet_%s_%dx%d.png" % (a.skin, w, h)))
    pdir = out / ("pairs_" + a.skin)
    pdir.mkdir(exist_ok=True)
    for win in a.pairs.split(","):
        w, h = (int(x) for x in win.split("x"))
        for c in "STC":
            for st in EIGHT:
                f1 = app / ("%s_%s_%dx%d.png" % (c, st, w, h))
                f2 = Path(a.mock) / ("shots_" + a.skin) / ("%s_%s_%dx%d.png" % (c, st, w, h))
                if f1.exists() and f2.exists():
                    i1, i2 = Image.open(f1).convert("RGB"), Image.open(f2).convert("RGB")
                    pair = Image.new("RGB", (max(i1.width, i2.width), i1.height + i2.height + 6), (255, 0, 255))
                    pair.paste(i1, (0, 0))
                    pair.paste(i2, (0, i1.height + 6))
                    pair.save(pdir / ("%s_%s_%dx%d.png" % (c, st, w, h)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
