#!/usr/bin/env python3
"""Do two simulation runs show the same lists? (the unit-effect record must not change what a participant sees)

Takes two output folders of ``qa/simulate_study.py`` (each holds ``export.zip`` and ``private/id_map.csv``), run with the same
``--seed``, ``--per-channel`` and ``--config`` on two branches, and compares, per participant, the movie ids of every
``recommendations-shown`` list in the order of the events. Participants are matched by their Prolific id (the simulation
gives them fixed ones); the direct-entry participants have no fixed id and are compared as a multiset of their list sequences.
It also counts, in each run, the lists that carry ``debug.unit_effect`` and how many of those are error records or have an
identity that was still pending, whose ratio differs from the existing moved_share, or whose h has the wrong size
(all of these must be 0 on the new branch).

    python qa/compare_lists.py qa/sim_base qa/sim_new

Exit code 0 when every list is identical, 1 otherwise (and a line says which participant and list differ).
"""
import base64
import collections
import csv
import json
import sys
import zipfile
from pathlib import Path


def load(folder):
    folder = Path(folder)
    with zipfile.ZipFile(folder / "export.zip") as z:
        events = [json.loads(line) for line in z.read("events.jsonl").decode("utf-8").splitlines() if line.strip()]
    with open(folder / "private" / "id_map.csv", newline="", encoding="utf-8") as fh:
        pid_of = {row["participant_code"]: row.get("prolific_pid") or "" for row in csv.DictReader(fh)}
    lists = collections.defaultdict(list)
    effect = collections.Counter()
    for e in events:
        if e["type"] != "recommendations-shown":
            continue
        payload = e["payload"] if isinstance(e["payload"], dict) else json.loads(e["payload"])
        lists[e["participant_code"]].append((e.get("approach_id"), [it["movie_id"] for it in payload.get("items") or []]))
        rec = (payload.get("debug") or {}).get("unit_effect")
        effect["lists"] += 1
        if rec is None:
            effect["without record"] += 1
        elif "error" in rec:
            effect["error record"] += 1
        else:
            effect["with record"] += 1
            if (rec.get("identity") or {}).get("status") != "ready":
                effect["identity not ready"] += 1
            norms = rec.get("norms") or {}
            if rec.get("operator") in ("latent-centroid", "latent-encoder") and abs(
                    float(norms.get("ratio", 0)) - float(norms.get("moved_share", 1))) > 1e-4:
                effect["ratio differs from moved_share"] += 1
            if len(base64.b64decode(rec.get("h_f32_b64", ""))) != 4 * int(rec.get("dim", -1)):
                effect["h of the wrong size"] += 1
    named = {pid_of.get(code) or code: seq for code, seq in lists.items() if pid_of.get(code)}
    anonymous = sorted(json.dumps(seq) for code, seq in lists.items() if not pid_of.get(code))
    return named, anonymous, effect


def main(a, b):
    named_a, anon_a, eff_a = load(a)
    named_b, anon_b, eff_b = load(b)
    bad = 0
    if not (named_a or anon_a) or not (named_b or anon_b) or not (set(named_a) & set(named_b) or (anon_a and anon_b)):
        print("NOTHING COMPARED: a run holds no lists, or no participant is in both runs")
        return 1
    for who in sorted(set(named_a) | set(named_b)):
        if named_a.get(who) != named_b.get(who):
            bad += 1
            la, lb = named_a.get(who) or [], named_b.get(who) or []
            first = next((i for i in range(max(len(la), len(lb))) if (la[i:i + 1] or [None]) != (lb[i:i + 1] or [None])), None)
            print("DIFFERENT lists for %s (first at list %s of %d / %d)" % (who, first, len(la), len(lb)))
    if anon_a != anon_b:
        bad += 1
        print("DIFFERENT lists among the direct-entry participants (%d vs %d of them)" % (len(anon_a), len(anon_b)))
    print("first run : %s" % dict(eff_a))
    print("second run: %s" % dict(eff_b))
    print("participants compared by id: %d, direct-entry: %d" % (len(set(named_a) & set(named_b)), len(anon_b)))
    print("LISTS IDENTICAL" if not bad else "LISTS DIFFER in %d place(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
