#!/usr/bin/env python3
"""Compare two anonymised event exports, e.g. the in-process walkthrough before and after a UI change.

Per event type: the count in each export and the payload keys (top level, the keys inside lists of objects such as
``control_state[]`` or ``items[]``, and inside small objects such as ``details``); for the browser's own events also
what they name: the labels of clicked buttons (a button's text is its logged label), the ``ui-event`` actions, the
``movie-feedback`` actions and whether they carry the list position, and the page-lifecycle paths. Counts depend on
the walk (the block order is random per study), so read the differences, not the totals.

    python qa/compare_event_exports.py BEFORE.zip AFTER.zip
"""

import json
import re
import sys
import zipfile
from collections import Counter

ID_KEY = re.compile(r"^(\d+|cluster_.*|unit_.*|neuron_.*)$")  # keys that are ids, not names (feature ids, rounds)
MOVIE = re.compile(r"\(\d{4}\)")  # a movie card (role=button): its label is the card's text, title first
ARTICLE_LAST = re.compile(r"^[^(]*, (The|A|An) \(")  # "Lion King, The (1994)": the stored order


def load(path):
    with zipfile.ZipFile(path) as z:
        return [json.loads(line) for line in z.read("events.jsonl").decode().splitlines() if line]


def payload_keys(payload):
    out = set()
    for key, value in (payload or {}).items():
        out.add(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    out |= {"%s[].%s" % (key, k) for k in item}
        elif isinstance(value, dict) and value and not any(ID_KEY.match(str(k)) for k in value):
            out |= {"%s.%s" % (key, k) for k in value}
    return out


def summary(events):
    s = {"count": Counter(), "keys": {}, "buttons": Counter(), "controls": Counter(), "ui_event": Counter(),
         "feedback": Counter(), "lifecycle": Counter()}
    for e in events:
        t, p = e["type"], e.get("payload") or {}
        s["count"][t] += 1
        s["keys"].setdefault(t, set()).update(payload_keys(p))
        if t == "ui.click":
            label = str(p.get("label"))
            if p.get("control") == "button" and MOVIE.search(label):
                s["controls"]["movie card"] += 1
                s["controls"]["movie card, title with its article last"] += bool(ARTICLE_LAST.search(label))
                # the label is the card's text cut at 80 characters: a long title cuts the mark buttons' words short
                s["controls"]["movie card, label with the mark buttons' text"] += "More like" in label
                continue
            s["controls"][p.get("control")] += 1
            if p.get("control") == "button":
                s["buttons"][label] += 1
        elif t == "ui-event":
            s["ui_event"]["%s/%s" % (p.get("action"), p.get("source"))] += 1
        elif t == "movie-feedback":
            s["feedback"]["%s%s" % (p.get("action"), "" if p.get("list_id") else " (no list position)")] += 1
        elif t == "page.lifecycle":
            s["lifecycle"][re.sub(r"/[A-Za-z0-9_-]{20,}", "/<id>", str(p.get("path")))] += 1
    return s


def side_by_side(title, a, b, only_diff=False):
    rows = []
    for key in sorted(set(a) | set(b), key=str):
        if only_diff and a.get(key, 0) and b.get(key, 0):
            continue
        rows.append("| %s | %s | %s |" % (key, a.get(key, 0), b.get(key, 0)))
    return ["", "### " + title, "", "| | before | after |", "|---|---:|---:|"] + rows if rows else []


def compare(before, after):
    a, b = summary(load(before)), summary(load(after))
    out = ["# Event export: %s (before) vs %s (after)" % (before, after)]
    out += side_by_side("Event types", a["count"], b["count"])
    out += ["", "### Payload keys that differ", ""]
    differ = False
    for t in sorted(set(a["keys"]) | set(b["keys"])):
        gone, new = a["keys"].get(t, set()) - b["keys"].get(t, set()), b["keys"].get(t, set()) - a["keys"].get(t, set())
        if gone or new:
            differ = True
            out.append("- %s: only before %s; only after %s" % (t, sorted(gone) or "-", sorted(new) or "-"))
    if not differ:
        out.append("- none")
    out += side_by_side("ui.click by control", a["controls"], b["controls"])
    out += side_by_side("Button labels clicked (movie cards apart; only labels seen in one export)",
                        a["buttons"], b["buttons"], True)
    out += side_by_side("ui-event action/source", a["ui_event"], b["ui_event"])
    out += side_by_side("movie-feedback", a["feedback"], b["feedback"])
    out += side_by_side("page.lifecycle paths", a["lifecycle"], b["lifecycle"])
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(compare(sys.argv[1], sys.argv[2]))
