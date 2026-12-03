#!/usr/bin/env python3
"""The automatic click log before and after a change of the page, from the event exports of walkthrough runs.

  python qa/compare_click_log.py --before a.zip[,b.zip] --after c.zip[,d.zip] > CLICK_LOG_CHANGES.md

For the `ui.click` events (payload: control kind, element_id when the control has an id, label = the first 80 characters of its
text, value for inputs) it prints, per control (kind + element id; controls without an id by kind + label):
  - the labels seen before and after; a control whose label set changed is RE-WORDED, a control seen only after is NEW, only before is GONE;
  - the counts before and after (they depend on the walk, see below);
and, for every other event type, the counts before and after, with the types whose counts are noise listed apart
(page.viewport, net.request, net.response, page.lifecycle: they follow the screenshot resizes and the aborted requests of the walk).
Movie cards (their label is "Title (year) Genres" and changes with the stubbed lists) and the elicitation gallery are one row each.
The walks are NOT deterministic (block order, which movies are shown), so compare walks of the same fixed block order and read the
counts as "equal up to the walk"; names, labels and payload keys must match.  Exit code 0 always: it is a report.
"""
import argparse
import collections
import json
import re
import sys
import zipfile

NOISE = {"page.viewport", "net.request", "net.response", "page.lifecycle"}
CARD = re.compile(r"\(\d{4}\)")


def load(paths):
    events = []
    for p in paths:
        with zipfile.ZipFile(p) as z:
            events += [json.loads(line) for line in z.read("events.jsonl").decode("utf-8").splitlines() if line.strip()]
    return events


def control_key(e):
    pl = e.get("payload") or {}
    kind, eid, label = pl.get("control", "?"), pl.get("element_id"), pl.get("label", "")
    if eid:
        return "%s#%s" % (kind, eid), label
    if kind in ("movie card", "button") and (CARD.search(label) or label.endswith("]")):
        return "%s (a movie card or gallery card, no id)" % kind, "(title varies)"
    if kind in ("button", "link", "radio"):
        return "%s (no id): %s" % (kind, label[:60]), label
    return "%s (no id)" % kind, label


def summarise(events):
    clicks = collections.defaultdict(lambda: [0, collections.Counter()])
    for e in events:
        if e.get("type") == "ui.click":
            k, label = control_key(e)
            clicks[k][0] += 1
            clicks[k][1][label] += 1
    types = collections.Counter(e.get("type") for e in events)
    keys = collections.defaultdict(set)
    for e in events:
        if e.get("type") != "ui.click":
            keys[e.get("type")] |= set((e.get("payload") or {}).keys())
    return clicks, types, keys


def short(c, n=3):
    items = c.most_common()
    s = "; ".join("%r x%d" % (lab[:60], k) for lab, k in items[:n])
    return s + (" ; ... %d more labels" % (len(items) - n) if len(items) > n else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    a = ap.parse_args(argv)
    bw, aw = a.before.split(","), a.after.split(",")
    b, af = summarise(load(bw)), summarise(load(aw))
    out = ["# Changes to the automatic click log (from exports)", "", "Before: %s" % ", ".join(bw), "", "After: %s" % ", ".join(aw), ""]
    cb, ca = b[0], af[0]
    new = sorted(set(ca) - set(cb))
    gone = sorted(set(cb) - set(ca))
    reworded = [k for k in sorted(set(cb) & set(ca)) if set(cb[k][1]) != set(ca[k][1]) and "(title varies)" not in cb[k][1]]
    out += ["## Controls", "", "| control (kind#id) | before: labels | after: labels | clicks before -> after | verdict |", "|---|---|---|---|---|"]
    for k in sorted(set(cb) | set(ca)):
        nb, lb = cb.get(k, [0, collections.Counter()])
        na, la = ca.get(k, [0, collections.Counter()])
        odd = " (one click, a button without id: probably a movie whose title has no year, not a control)" if (
            k.startswith("button (no id)") and max(na, nb) == 1) else ""
        if k in new:
            verdict = "NEW" + odd
        elif k in gone:
            verdict = "GONE" + odd
        elif k in reworded:
            verdict = "RE-WORDED"
        else:
            verdict = "same"
        out.append("| %s | %s | %s | %d -> %d | %s |" % (k, short(lb) or "-", short(la) or "-", nb, na, verdict))
    out += ["", "NEW: %s" % (", ".join(new) or "none"), "", "GONE: %s" % (", ".join(gone) or "none"), "",
            "RE-WORDED: %s" % (", ".join(reworded) or "none"), ""]
    tb, ta = b[1], af[1]
    out += ["## Event kinds (counts; noise types listed last)", "", "| type | before | after | note |", "|---|---|---|---|"]
    for t in sorted((set(tb) | set(ta)) - NOISE):
        out.append("| %s | %d | %d | %s |" % (t, tb[t], ta[t], "" if tb[t] == ta[t] else "DIFFERS (read with the walk's order and the notes)"))
    for t in sorted((set(tb) | set(ta)) & NOISE):
        out.append("| %s | %d | %d | noise (resizes and aborted requests of the walk) |" % (t, tb[t], ta[t]))
    out += ["", "## Payload keys per event type that differ", ""]
    kb, ka = b[2], af[2]
    diffs = [(t, sorted(kb[t] ^ ka[t])) for t in sorted(set(kb) | set(ka)) if kb[t] != ka[t]]
    out += ["- %s: %s" % d for d in diffs] or ["none"]
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
