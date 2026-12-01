"""Session length from the simulator's step counts (qa/simulate_study.py -> generator.json), for the time estimate
the intro states (THREEWAY.md: about 33 minutes; task 7 of the three-way app session, 2026-11-26).

The simulator counts what each completer did: pages, lists, selections, slider steps, text requests, marks, the
questionnaire pages. The questionnaires' item counts are read from the files the config names. Each step gets a
time from SECONDS below. These are ASSUMPTIONS (no timing of real participants exists for this design yet; the
pilot measures it: participants.csv block_s and the study-complete time); they are printed with the result, with a
low and a high band (x 0.75, x 1.3). The same assumptions applied to the two-way simulation give the reference the
approved intro text states (20-25 minutes); that is a consistency check, nothing is fitted to it.

    python qa/estimate_session_time.py qa/sim3          # the three-way simulation
    python qa/estimate_session_time.py qa/sim qa/sim3   # both, side by side
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QDIR = REPO / "server" / "static" / "questionnairs"

#: seconds per step (assumptions; see the module docstring)
SECONDS = {
    "consent": 90,            # intro and consent page, read once
    "elicitation": 150,       # pick at least 5 movies (search included)
    "goal": 45,               # write the goal of a block (<= 200 characters)
    "steering-page": 30,      # read the block's instructions once
    "list": 45,               # look at a list of 20 posters and select (each list of a block)
    "approve": 3,             # "I'm done with the selection" (each list but the starting list; none in round 1)
    "slider-step": 40,        # S: find and move sliders in a round (search included)
    "text-request": 45,       # T: write a request and read its bars
    "mark": 8,                # C: decide on and click one "more / less like this"
    "c-request": 10,          # C: read the bars of a round
    "likert-item": 7,         # one 7-point item (the attention check included)
    "block-transition": 10,   # "Continue to the questionnaire", page loads
    "recall-aid": 30,         # final page: read what was asked for and shown per block
    "rank-row": 6,            # final page: place one approach in one ranking
    "choice": 6,              # final page: one forced choice (two-way page) or one select / radio
    "free-text": 40,          # final page: "what was this study testing?"
}
BANDS = (0.75, 1.3)


def questionnaire_items(name: str) -> dict:
    html = (QDIR / name).read_text(encoding="utf-8")
    radios = set(re.findall(r'type="radio" name="([a-z0-9_]+)"', html))
    return {"radio": len(radios), "select": html.count("<select"), "textarea_required": len(
        re.findall(r"<textarea[^>]*required", html)), "rank_tokens": html.count("%%RANKING_HTML%%")}


def session_seconds(steps: dict, conf: dict, n_blocks: int) -> dict:
    block_q = questionnaire_items(conf["models"][0]["phase_questionnaire_file"])
    final_q = questionnaire_items(conf["questionnaire_file"])
    lists = steps.get("steering-page", 0) + steps.get("adjust", 0)
    parts = {
        "consent": SECONDS["consent"] * steps.get("join", 0),
        "elicitation": SECONDS["elicitation"] * steps.get("elicitation", 0),
        "goals": SECONDS["goal"] * steps.get("goal", 0),
        "instructions": SECONDS["steering-page"] * steps.get("steering-page", 0),
        "lists and selections": SECONDS["list"] * lists + SECONDS["approve"] * steps.get("approve", 0),
        "S steering": SECONDS["slider-step"] * steps.get("slider-steps", 0),
        "T steering": SECONDS["text-request"] * steps.get("text-requests", 0),
        "C steering": SECONDS["mark"] * steps.get("example-marks", 0) + SECONDS["c-request"] * steps.get("c-requests", 0),
        "block questionnaires": (SECONDS["likert-item"] * block_q["radio"] + SECONDS["block-transition"])
        * steps.get("block-questionnaire", 0),
        "final page": steps.get("final-questionnaire", 0) * (
            SECONDS["recall-aid"]
            + (SECONDS["rank-row"] * 4 * n_blocks if final_q["rank_tokens"] else 0)
            + SECONDS["choice"] * (final_q["radio"] + final_q["select"])
            + SECONDS["free-text"] * final_q["textarea_required"]),
    }
    return parts


def estimate(sim_dir: Path) -> dict:
    g = json.loads((sim_dir / "generator.json").read_text(encoding="utf-8"))
    conf = json.loads((REPO / g.get("config", "qa/configs/study_s_vs_t.json")).read_text(encoding="utf-8"))
    n_blocks = len(conf["models"])
    done = [p["result"]["steps"] for p in g["participants"] if (p.get("result") or {}).get("completed")]
    per = [session_seconds(s, conf, n_blocks) for s in done]
    totals = sorted(sum(x.values()) for x in per)
    median = statistics.median(totals)
    parts = {k: statistics.median(x[k] for x in per) for k in per[0]}
    return {"config": g.get("config"), "blocks": n_blocks, "completers": len(done), "median_s": median,
            "min_s": totals[0], "max_s": totals[-1], "parts_s": parts, "steps_example": done[0],
            "early_finishes": sum(len(s.get("early") or {}) for s in done),
            "stated": conf.get("time_estimate")}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dirs = [Path(a) for a in argv] or [REPO / "qa" / "sim3"]
    print("Assumed seconds per step (not measured; the pilot measures them):")
    print("  " + ", ".join("%s %d" % kv for kv in SECONDS.items()))
    for d in dirs:
        e = estimate(d)
        m = e["median_s"] / 60
        print("\n%s: %d blocks, %d simulated completers (config %s; the intro states %r)" % (
            d, e["blocks"], e["completers"], e["config"], e["stated"]))
        for k, v in e["parts_s"].items():
            print("  %-22s %5.1f min" % (k, v / 60))
        print("  session (median): %.1f min; band x%.2f-x%.2f: %.0f-%.0f min; range over completers %.1f-%.1f min"
              % (m, BANDS[0], BANDS[1], m * BANDS[0], m * BANDS[1], e["min_s"] / 60, e["max_s"] / 60))
        print("  one completer's step counts: %s" % json.dumps(e["steps_example"], sort_keys=True))
        print("  early finishes (2026-12-01): %d blocks of %d completers finished early; round 1 has no confirmation, so "
              "'approve' counts one per list from round 2 on" % (e["early_finishes"], e["completers"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
