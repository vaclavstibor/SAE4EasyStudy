#!/usr/bin/env python3
"""Every step of a participant's session, from the anonymised event export alone (rewritten 2026-11-28).

Usage:
    python scripts/reconstruct_journey.py <export.zip | events.csv> [--participant P-xxxxxxxxxx] [--rounds 3]
                                          [--verbose] [--limit N] [--width W]

Reads the export of the event log (Export anonymised (ZIP) on the results page, or ``python -m
server.scripts.eventlog export``) and prints, per participant, one line per step in the order it happened:

    time  #seq  block:approach  round  action | object | value

``round`` is R1..R3 (the list on screen when the action happened) or ``final`` (the final list); ``-`` outside a
block. Free text (goals, text requests, comments) reads ``[withheld: free text]`` in an anonymised export.
``--verbose`` also prints the browser bookkeeping (every click, request and response, autosaves).

The steps come from :mod:`server.plugins.steering.results.steps`, which the results page's Journey view uses too.
The older version of this script read the raw admin JSON (``/export-raw``; participant identifiers, the legacy
timeline without the browser events, the marks of the click condition or the order the participant met the
approaches); it was not right for the three-way study and is replaced.
"""

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

from server.plugins.steering.results import steps  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="the export ZIP (or its events.csv)")
    ap.add_argument("--participant", "-p", help="participant code (default: every participant)")
    ap.add_argument("--rounds", type=int, default=3, help="rounds per block (the study's num_iterations; default 3)")
    ap.add_argument("--verbose", "-v", action="store_true", help="also every click, request, response and autosave")
    ap.add_argument("--limit", type=int, default=0, help="print at most N steps per participant")
    ap.add_argument("--width", type=int, default=0, help="cut lines longer than W characters")
    a = ap.parse_args(argv)

    by_code = steps.load_export(a.export)
    codes = [a.participant] if a.participant else sorted(by_code)
    if a.participant and a.participant not in by_code:
        print("no participant %s in the export (%d participants)" % (a.participant, len(by_code)), file=sys.stderr)
        return 1
    for code in codes:
        step_list = steps.steps(by_code[code], rounds=a.rounds, verbose=a.verbose)
        print("participant %s: %d steps" % (code, len(step_list)))
        out = steps.lines(step_list, width=a.width or None)
        for line in out[: a.limit or None]:
            print("  " + line)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
