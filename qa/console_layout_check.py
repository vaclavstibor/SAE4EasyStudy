#!/usr/bin/env python3
"""Layout sweep of the console steering page (rules 4 and 5 of the study, plan B3 step 2). In-process, stubbed recommender.

  python qa/console_layout_check.py [--out DIR] [--skins light,dark] [--quick] [--only S,T,C]

Per skin and condition, one walk (qa/console_shots.py) to the states r1-start and r2-locked and, at every window of the sweep,
the probe qa/console_probe.js plus the checks below.  Windows: W {1280,1366,1440,1536,1680,1920} x H {600,650,730,800,900,950};
{2560x1440, 3440x1000, 1920x1200, 1600x1000}; emulated browser zoom (viewports 1164x545, 1242x591, 1491x709); 1100x560 and 1000x500 are
below the study's minimum, there only "nothing throws, the gate shows" is checked; one run at device pixel ratio 2 (1366x650).
Checks per window: no page scroll; 20 cards in two rows of ten, all inside the window; the main button inside; no text under 12 px;
nothing overflowing in the console (A0.17 whitelist); text not clipped sideways; rendered-pixel text contrast 4.5:1 (3:1 from 18 px);
at most one filled primary button; the same console, zone and card boxes in S, T and C (rule 4); the skin attribute and token equal the
study setting; the plot popover opened on the first and on the last card of a row fits the window; the cards sit centred in wide windows;
in S all 16 concept tiles complete at every window wider than 1330 px (INFO only: width 1280, and from 1700 px wide under 650 px high).
Exit 0 only when every check passes.  Pictures: DIR/<skin>/<COND>_<state>_<W>x<H>.png only for --pictures.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

WS = (1280, 1366, 1440, 1536, 1680, 1920)
HS = (600, 650, 730, 800, 900, 950)
STUDY = [(w, h) for w in WS for h in HS]
EXTRA_WINDOWS = [(2560, 1440), (3440, 1000), (1920, 1200), (1600, 1000)]
ZOOM = [(1491, 709)]                  # browser zoom that stays inside the study's minimum window
BELOW = [(1100, 560), (1000, 500), (1164, 545), (1242, 591)]   # below the study's minimum (1280x600; the last two are 1280x600 at 110 % and 1366x650 at 110 % browser zoom): the gate shows
STATES = ["r1-start", "r1-changes-waiting", "r2-locked", "r2-finish-confirm"]
def check_probe(p, win, skin, cond, state):
    """The failed checks of one probe result as a list of text lines."""
    W, H = win
    bad = []
    sc = p["scroll"]
    if not (sc["docH"] <= H and sc["docW"] <= W and sc["bodyH"] <= H and sc["bodyW"] <= W and sc["y"] == 0):
        bad.append("page scroll %s" % sc)
    if not (p["n_cards"] == 20 and p["card_inside"]):
        bad.append("20 cards inside the window: %s inside=%s" % (p["n_cards"], p["card_inside"]))
    if not (p["rows"] == 2 and p["per_row"] == [10, 10]):
        bad.append("two rows of ten: %s" % p["per_row"])
    if p["primary"] and not all(x["inside"] for x in p["primary"]):
        bad.append("main button not inside: %s" % p["primary"])
    if not p["primary"]:
        bad.append("no main button on screen")
    if p["small_text"]:
        bad.append("text under 12 px %s" % p["small_text"])
    # inner scrolling of the slider grid is allowed at the study's smallest window only (rule 5): the overflow whitelist of the probe
    if p["overflow"]:
        bad.append("overflow in the console %s" % p["overflow"])
    if p["zoneA_fit"] is False:
        bad.append("zone A: a step outside the zone %s" % p["coach"])
    if p["zoneC_fit"] is False:
        bad.append("zone C: a child outside the footer")
    if p["clipped"]:
        bad.append("clipped strip or bar text %s" % p["clipped"])
    if p["clip"]:
        bad.append("text clipped sideways %s" % p["clip"])
    if p["contrast_low"]:
        bad.append("contrast below the limit %s" % p["contrast_low"])
    if p["contrast_n"] < 20:
        bad.append("contrast measured on only %d text nodes (the probe sees too little)" % p["contrast_n"])
    if len(p["primary_filled"]) > 1:
        bad.append("more than one filled primary button %s" % p["primary_filled"])
    if p["skin"] != skin or not p["ground"]:
        bad.append("skin %s / token %r, study setting %s" % (p["skin"], p["ground"], skin))
    for k, pb in enumerate(p.get("popover") or []):
        if pb is None:
            bad.append("the plot popover did not open on card %s of the row" % ("first" if k == 0 else "last"))
        elif pb["l"] < -0.5 or pb["t"] < -0.5 or pb["r"] > pb["w"] + 0.5 or pb["b"] > pb["h"] + 0.5:
            bad.append("the plot popover leaves the window: %s" % pb)
    # every window wider than 1330 px shows all 16 concepts (6x3 grid); up to 1330 px the grid is 4x4 and scrolls inside (INFO lines).
    # One exception: a window from 1700 px wide that is lower than 650 px (large type, low console) shows 12 (INFO).
    if cond == "S" and state == "r1-start" and p.get("tiles") and W > 1330 and not (W >= 1700 and H < 650):
        if p["tiles"]["inside"] != p["tiles"]["n"] or p["tiles"]["n"] != 16:
            bad.append("S: %d of %d tiles complete in the grid (16 of 16 expected)" % (p["tiles"]["inside"], p["tiles"]["n"]))
    if W >= 1920 and p.get("centred") and abs(p["centred"][0] - p["centred"][1]) > 2:
        bad.append("cards not centred: margins %s" % p["centred"])
    return bad


def run(repo, cond, skin, d, windows, pictures, below, dpr):
    """One process per walk (the app's session table can only be declared once per process): qa/console_shots.py with the probe."""
    d = Path(d)
    cmd = [sys.executable, str(HERE / "console_shots.py"), "--repo", str(repo), "--cond", cond, "--skin", skin, "--out", str(d),
           "--windows", ",".join("%dx%d" % w for w in windows), "--states", ",".join(STATES), "--probe", str(HERE / "console_probe.js"),
           "--popover", "r1-start", "--dpr", str(dpr)]
    if below:
        cmd += ["--below", ",".join("%dx%d" % w for w in below)]
    if not pictures:
        cmd.append("--no-pictures")
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    f = d / ("%s_%s_log.json" % (cond, skin))
    return json.loads(f.read_text()) if f.exists() else {"console": [], "app_errors": [], "probe": {"FAILED": "no log written"}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(HERE.parent))
    ap.add_argument("--out", default=str(HERE / "screenshots" / "console_layout"))
    ap.add_argument("--skins", default="light,dark")
    ap.add_argument("--only", default="S,T,C")
    ap.add_argument("--quick", action="store_true", help="the five study windows only (a smoke run)")
    ap.add_argument("--pictures", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    five = [(1920, 950), (1536, 730), (1440, 900), (1366, 650), (1280, 600)]
    windows = five if a.quick else sorted(set(STUDY + EXTRA_WINDOWS + ZOOM + five))
    fails, n = [], 0
    info = []
    allp = {}
    for skin in a.skins.split(","):
        for cond in a.only.split(","):
            d = out / skin
            res = run(a.repo, cond, skin, d, windows, a.pictures, [] if a.quick else BELOW, 1)
            if res["probe"].get("FAILED"):
                fails.append("%s %s: walk failed: %s" % (skin, cond, res["probe"]["FAILED"]))
            for e in res["app_errors"]:
                fails.append("%s %s: app error %s" % (skin, cond, str(e)[:200]))
            for c in res["console"]:
                if c["type"] in ("error", "pageerror"):
                    fails.append("%s %s: console %s" % (skin, cond, c["text"][:200]))
            for key, p in res["probe"].items():
                if key == "FAILED":
                    continue
                state, win = key.rsplit("_", 1)
                w, h = (int(x) for x in win.split("x"))
                if (w, h) in BELOW:   # below the study's minimum window: the gate must show; nothing else is claimed
                    n += 1
                    if not p.get("gate_shown"):
                        fails.append("%s %s %s %s: the resolution gate does not show" % (skin, cond, state, win))
                    continue
                allp[(skin, cond, state, (w, h))] = p
                if cond == "S" and state == "r1-start" and p.get("tiles") and p["tiles"]["inside"] != p["tiles"]["n"]:
                    info.append("%s S %dx%d: %d of %d slider tiles complete in the grid (the rest scrolls inside the zone)" % (skin, w, h, p["tiles"]["inside"], p["tiles"]["n"]))
                n += 1
                for line in check_probe(p, (w, h), skin, cond, state):
                    fails.append("%s %s %s %s: %s" % (skin, cond, state, win, line))
            if not a.quick:   # one run at device pixel ratio 2 (retina): the same checks at the two smallest study windows
                r2 = run(a.repo, cond, skin, out / (skin + "_dpr2"), [(1366, 650), (1280, 600)], False, [], 2)
                for key, p in r2["probe"].items():
                    if key == "FAILED":
                        fails.append("%s %s dpr2: walk failed" % (skin, cond))
                        continue
                    state, win = key.rsplit("_", 1)
                    n += 1
                    for line in check_probe(p, tuple(int(x) for x in win.split("x")), skin, cond, state):
                        fails.append("%s %s %s %s @dpr2: %s" % (skin, cond, state, win, line))
        # rule 4: the same boxes in S, T and C at every window and state
        for state in STATES:
            for win in windows:
                ps = [allp.get((skin, c, state, win)) for c in "STC"]
                if not all(ps):
                    continue
                for what in ("console", "zoneA", "footer", "list", "strip", "zoneB", "cards"):
                    vals = [p[what] for p in ps]
                    n += 1
                    if not (vals[0] == vals[1] == vals[2]):
                        fails.append("%s %s %dx%d: the %s box differs between S, T and C: %s" % (skin, state, win[0], win[1], what, str(vals)[:240]))
    for f in fails[:120]:
        print("FAIL", f)
    for line in sorted(set(info)):
        print("INFO", line)
    print("console layout check: %d checks, %d failed (windows %d, skins %s, states %s)" % (n, len(fails), len(windows), a.skins, ",".join(STATES)))
    (out / "report.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"checks": n, "failed": fails, "info": sorted(set(info))}, indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
