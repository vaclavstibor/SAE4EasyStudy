"""Check a simulated study (qa/simulate_study.py) against its generator. Prints one PASS/FAIL line per criterion and
exits 1 on any FAIL (app session 2026-11-19, step 6).

    python qa/check_simulation.py [qa/sim]

Criteria:
 1. the simulator ran every participant without an error;
 2. the admin counts equal the generator's: started, completed, by order, by channel (monitor and live status);
 3. the completeness check flags exactly the dropouts;
 4. the export holds no Prolific ID, session ID or direct code, and the ID map matches the generator;
 5. every event type has its expected count (from the generator's own action counts), nothing else is logged,
    and the injected database error went to the outbox and was replayed (one replayed event, empty outbox);
 6. study/analysis on the export reproduces the generator: starts, duplicates, completers, dropout stages, and
    for F1-F4 the exact number choosing S among the completers (two approaches; three approaches: the three-way
    loader, study/analysis/threeway.py, and the exact pairwise counts on every criterion);
 7. every Prolific finisher was redirected with the study's completion code; every direct finisher saw their code;
 8. (three approaches) every completer's rankings are in the export, mapped back to s, t, c exactly as generated;
 9. every block's summary reports the selection confirmed last (the final list's included; every fourth participant
    selects only on the final lists), and the order stored at the start is the participant's order (2026-11-28).
Criterion 5 also checks the no-steering rule (a round without change: the list says so), the R11 field
(replaced_share against list_without_step), condition C's events and the slider pool (5h: every slider shown and
every slider moved is in the study's pool when the config sets slider_pool = "not_mixed"; every session records
the option in its config snapshot).
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
THESIS = REPO.parent  # the thesis repository holds study/analysis
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  -- " + detail) if detail else ""), flush=True)


def rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8"))))


def _final_payloads(files, id_map, people):
    """{generator key: the final-questionnaire payload of that participant} through the private ID map."""
    events = rows(files["events.csv"])
    finals = {e["participant_code"]: json.loads(e["payload"]) for e in events if e["type"] == "final-questionnaire"}
    by_pid = {r["prolific_pid"]: r["participant_code"] for r in id_map if r["prolific_pid"]}
    by_direct = {r["direct_code"]: r["participant_code"] for r in id_map if r["direct_code"]}
    out = {}
    for p in people:
        r = p.get("result") or {}
        code = by_pid.get(p["pid"]) if p["channel"] == "prolific" else by_direct.get(r.get("participant_code"))
        if code in finals:
            out[p["key"]] = finals[code]
    return out


def check_ranks_in_export(people, files, id_map, model_ids):
    finals = _final_payloads(files, id_map, people)
    finishers = [p for p in people if p["dropout"] is None]
    bad = []
    for p in finishers:
        pay = finals.get(p["key"]) or {}
        want = {f: {c: i + 1 for i, c in enumerate(conds)} for f, conds in p["ranks"].items()}
        labels = p["result"]["approach_labels"]
        if pay.get("rank_conditions") != want or pay.get("label_to_condition") != {labels[i]: c for i, c in enumerate(model_ids)}:
            bad.append(p["key"])
        for f, conds in p["ranks"].items():
            for a, b in itertools.combinations(model_ids, 2):
                winner = a if conds.index(a) < conds.index(b) else b
                if (pay.get("rank_pairwise") or {}).get(f, {}).get("%s_vs_%s" % (a, b)) != winner:
                    bad.append("%s %s %s_vs_%s" % (p["key"], f, a, b))
    check("8 every completer's rankings are in the export, mapped back to the conditions (ranks and pairwise)",
          not bad and len(finals) == len(finishers), "%d payloads for %d completers; wrong: %s" % (
              len(finals), len(finishers), bad[:5]))


def check_block_summaries_and_order(people, files, id_map, model_ids, iterations):
    """9a: every finished block's summary (approach-complete: final_liked_count, final_liked_movie_ids) is the selection
    confirmed last in the block, the final list's included, and what the participant selected (every-list: one per list but the starting list,
    rounds; final-only: 1). 9b: the order stored at the start (study-started, sae_study_run) is the participant's
    order: the order assigned (approach-order-assigned, the generator) and the order of the blocks run (2026-11-28)."""
    events = rows(files["events.csv"])
    by_code = {}
    for e in events:
        by_code.setdefault(e["participant_code"], []).append(e)
    runs = {r["participation_id"]: r for r in rows(files["sae_study_run.csv"])}
    by_pid = {r["prolific_pid"]: r["participant_code"] for r in id_map if r["prolific_pid"]}
    by_direct = {r["direct_code"]: r["participant_code"] for r in id_map if r["direct_code"]}
    bad_sel, bad_order, n_blocks, n_final_only, n_checked = [], [], 0, 0, 0
    for p in people:
        r = p.get("result") or {}
        code = by_pid.get(p["pid"]) if p["channel"] == "prolific" else by_direct.get(r.get("participant_code"))
        if code is None:
            continue
        evs = sorted(by_code.get(code, []), key=lambda e: int(e["seq"]))
        last = {}
        for e in evs:
            pay = json.loads(e["payload"] or "{}")
            if e["type"] == "preferences-approved":
                last[e["approach_index"]] = sorted({int(m) for m in pay.get("liked_movies") or []})
            elif e["type"] == "approach-complete":
                n_blocks += 1
                n_final_only += p.get("select") == "final-only"
                confirmed = last.get(e["approach_index"], [])
                # round 1 has no selection step; a block finished early at round k confirmed rounds 2 .. k
                early = (r.get("steps", {}).get("early") or {}).get(str(e["approach_index"]))
                want_n = 1 if p.get("select") == "final-only" else (early["round"] - 1 if early else iterations)
                if (pay.get("final_liked_count") != len(confirmed) or sorted(pay.get("final_liked_movie_ids") or [])
                        != confirmed or pay.get("final_liked_count") != want_n):
                    bad_sel.append("%s block %s: %s vs confirmed %d, planned %d" % (
                        p["key"], e["approach_index"], pay.get("final_liked_count"), len(confirmed), want_n))
        order = r.get("approach_order") or []
        started = [json.loads(e["payload"]) for e in evs if e["type"] == "study-started"]
        assigned = [json.loads(e["payload"]) for e in evs if e["type"] == "approach-order-assigned"]
        blocks = [e["approach_id"] for e in sorted((e for e in evs if e["type"] == "approach-started"),
                                                   key=lambda e: int(e["approach_index"]))]
        run = runs.get(code) or {}
        if started and order:
            n_checked += 1
            if (started[0].get("approach_order") != order or not assigned or assigned[0].get("approach_order") != order
                    or started[0].get("effective_order") != assigned[0].get("effective_order")
                    or blocks != [model_ids[i] for i in order][:len(blocks)]
                    or json.loads(run.get("approach_order") or "null") != order):
                bad_order.append("%s: started %s, assigned %s, blocks %s, run %s, generator %s" % (
                    p["key"], started[0].get("approach_order"), assigned[0].get("approach_order") if assigned else None,
                    blocks, run.get("approach_order"), order))
    check("9a every block's summary (final_liked_count, final_liked_movie_ids) is the selection confirmed last, the final "
          "list's included", not bad_sel and n_blocks > 0 and n_final_only > 0,
          "%d finished blocks (%d of participants who select only on the final list); wrong %s" % (
              n_blocks, n_final_only, bad_sel[:3]))
    check("9b the order stored at the start (study-started, sae_study_run) is the order assigned and the order of the "
          "blocks run", not bad_order and n_checked > 0, "%d participants; wrong %s" % (n_checked, bad_order[:3]))


def check_threeway_analysis(g, people, files, started, load):
    try:
        from study.analysis import threeway
    except ImportError as exc:
        check("6 study/analysis/threeway.py is importable", False, str(exc))
        return
    data = load.parse(files)
    valid, completers, lines, counts = threeway.population3(data["participants"], {})
    finishers = [p for p in people if p["dropout"] is None]
    check("6a analysis (three-way): starts, duplicates, completers",
          (counts["starts"], counts["dups"], counts["completers"]) == (started, 0, len(finishers)),
          "analysis %s, generator starts %d completers %d" % (counts, started, len(finishers)))
    want_stage = Counter(g["stage_of_dropout"][p["dropout"]] for p in people if p["dropout"])
    got_stage = Counter(threeway.dropout_stage3(p) for p in data["participants"] if not p.finished)
    check("6b analysis (three-way): dropout by stage", got_stage == want_stage,
          "%s vs %s" % (dict(got_stage), dict(want_stage)))
    rows3 = threeway.make_rows3(completers)
    from study.analysis import fields as F

    got, want = {}, {}
    for crit, field in F.RANK.items():
        for x, y in itertools.permutations(F.CONDITIONS3, 2):
            got[(crit, x, y)] = sum(1 for r in rows3 if threeway.prefers(r, crit, x, y))
            want[(crit, x, y)] = sum(1 for p in finishers if p["ranks"][field].index(x) < p["ranks"][field].index(y))
    diff = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
    check("6c analysis (three-way): exact pairwise counts on every criterion (all completers)",
          not diff and len(rows3) == len(finishers), "n = %d; differences %s" % (len(rows3), dict(list(diff.items())[:4])))
    print("INFO  valid participants in the primary population: %d (the time rule excludes simulated participants: "
          "they finish in seconds)" % counts["valid"])


def check_early_finish(people, id_map, events, iterations):
    """5k a block finished early (2026-12-01): one block-finished-early per planned early finish, at the planned round, with
    round - 1 list requests behind it and no list after it; its approach-complete says finished_early and rounds_used,
    and every other finished block says False and num_iterations; the changes that were waiting are logged."""
    from collections import defaultdict

    by_pid = {r["prolific_pid"]: r["participant_code"] for r in id_map if r["prolific_pid"]}
    by_direct = {r["direct_code"]: r["participant_code"] for r in id_map if r["direct_code"]}
    planned = {}
    for p in people:
        r = p.get("result") or {}
        code = by_pid.get(p["pid"]) if p["channel"] == "prolific" else by_direct.get(r.get("participant_code"))
        for pos, info in ((r.get("steps") or {}).get("early") or {}).items():
            planned[(code, int(pos))] = info
    per = defaultdict(list)
    for e in events:
        if e["type"] in ("block-finished-early", "feature-adjustment", "recommendations-shown", "approach-complete",
                         "preferences-approved"):
            per[(e["participant_code"], int(e["approach_index"]))].append(e)
    finished = early_seen = bad = 0
    for key, evs in per.items():
        evs.sort(key=lambda x: int(x["seq"]))
        types = [e["type"] for e in evs]
        done = [json.loads(e["payload"]) for e in evs if e["type"] == "approach-complete"]
        if not done:
            continue
        finished += 1
        fin = [json.loads(e["payload"]) for e in evs if e["type"] == "block-finished-early"]
        want = planned.get(key)
        if want is None:
            ok = not fin and done[0].get("finished_early") is False and done[0].get("rounds_used") == iterations
        else:
            early_seen += 1
            after = types[types.index("block-finished-early") + 1:] if fin else ["?"]
            ok = (len(fin) == 1 and fin[0]["round"] == want["round"] and fin[0]["rounds_used"] == want["round"] - 1
                  and fin[0]["pending_changes"] is want["pending"] and types.count("feature-adjustment") == want["round"] - 1
                  and "recommendations-shown" not in after and "preferences-approved" not in after
                  and done[0].get("finished_early") is True and done[0].get("rounds_used") == want["round"] - 1)
        bad += not ok
    check("5k blocks finished early: the event, the round, the requests behind it, no list after it, the block summary "
          "(finished_early, rounds_used); every other block ran its %d rounds" % iterations,
          early_seen > 0 and bad == 0 and early_seen == len(planned),
          "%d finished blocks, %d finished early (planned %d), %d wrong" % (finished, early_seen, len(planned), bad))


def check_starting_list(events):
    """5j round 1 shows the starting list (2026-12-01): no selection is confirmed before the block's first list request,
    and every later list request is preceded by its confirmation: a finished block has as many preferences-approved
    as list requests (rounds 2 and 3, and the final list)."""
    from collections import defaultdict

    per = defaultdict(list)
    for e in events:
        if e["type"] in ("preferences-approved", "feature-adjustment", "approach-complete"):
            per[(e["participant_code"], e["approach_index"])].append(e)
    blocks = bad = 0
    for evs in per.values():
        seq = [e["type"] for e in sorted(evs, key=lambda x: int(x["seq"]))]
        if "approach-complete" not in seq:
            continue
        blocks += 1
        requests, approvals = seq.count("feature-adjustment"), seq.count("preferences-approved")
        if seq and seq[0] != "feature-adjustment" or approvals != requests:
            bad += 1
    check("5j round 1 has no selection step: the first event of every finished block is its first list request and the "
          "block has as many confirmations as list requests (the final list's included)",
          blocks > 0 and bad == 0, "%d finished blocks, %d differ" % (blocks, bad))


def check_text_requests_add_up(events):
    """5i condition T (2026-12-01): the requests of a block add up. The export withholds the clause texts, so the
    replay uses what the merge rule keeps: the sum of sign x count over the clauses that acted. At every list it must
    be the sum at the previous list plus the signs of the draft that was committed (a repeat adds one, an opposite
    sign takes one back, a new clause is appended: each moves the sum by the clause's sign), the committed draft must
    be the last request applied before the list, and the first list of a block starts from nothing."""
    from collections import defaultdict

    per = defaultdict(list)
    for e in events:
        if e["type"] in ("text-steering-parsed", "feature-adjustment"):
            per[(e["participant_code"], e["approach_index"])].append(e)
    lists = bad = repeats = 0
    for evs in per.values():
        net, draft = 0, []
        for e in sorted(evs, key=lambda x: int(x["seq"])):
            pay = json.loads(e["payload"])
            if e["type"] == "text-steering-parsed":
                if pay.get("changed") is not False and pay.get("requests"):
                    draft = [c["sign"] for c in pay["requests"]["draft"]]
            elif pay.get("text_requests") is not None:
                acted = pay["text_requests"]["acted"]
                committed = [c["sign"] for c in pay["text_requests"]["draft_committed"]]
                now = sum(c["sign"] * c["count"] for c in acted)
                lists += 1
                repeats += any(c["count"] > 1 for c in acted)
                if committed != draft or now != net + sum(committed):
                    bad += 1
                net, draft = now, []
    check("5i condition T: the clauses that acted at each list add up (sum of sign x count = the previous list's + the "
          "committed request's signs; the committed request is the last one applied)",
          lists > 0 and bad == 0 and repeats > 0,
          "%d lists replayed, %d differ, %d lists with a repeated clause" % (lists, bad, repeats))


def check_slider_pool(g, files, events, adjust):
    """5h: the sliders the simulated participants saw (every screen of every slider block, from the session) and
    moved (the logged feature-adjustment requests) against the study's slider pool; the option in every session."""
    conf = json.loads((REPO / g["config"]).read_text(encoding="utf-8"))
    pool_name = str(conf.get("slider_pool") or "all").strip().lower()
    pool_file = REPO / "server/plugins/steering/slider_pools/not_mixed_TopKSAE-1024.json"
    pool = set(json.loads(pool_file.read_text(encoding="utf-8"))["cluster_ids"])
    snapshots = Counter(json.loads(r["config_snapshot"]).get("slider_pool") for r in rows(files["sae_study_run.csv"]))
    sl = g.get("sliders") or {}
    offered = set(sl.get("offered") or [])
    moved = {str(k) for x in adjust for k, v in (x.get("raw_cluster_adjustments") or {}).items() if abs(float(v)) > 0.001}
    ok = sl.get("screens", 0) > 0 and offered and moved and set(snapshots) == {pool_name}
    if pool_name == "not_mixed":
        ok = ok and offered <= pool and moved <= pool and set(sl.get("moved") or []) <= pool
    check("5h slider pool %r: every slider shown and moved is in the pool (when it is not_mixed); every session "
          "records the option" % pool_name, bool(ok),
          "%d slider screens, %d distinct sliders shown, %d moved; outside the not_mixed pool of %d: shown %d, moved "
          "%d; sessions by slider_pool %s" % (sl.get("screens", 0), len(offered), len(moved), len(pool),
                                              len(offered - pool), len(moved - pool), dict(snapshots)))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    sim = Path(argv[0] if argv else REPO / "qa" / "sim")
    g = json.loads((sim / "generator.json").read_text(encoding="utf-8"))
    monitor = json.loads((sim / "monitor.json").read_text(encoding="utf-8"))
    status = json.loads((sim / "status.json").read_text(encoding="utf-8"))
    completeness = json.loads((sim / "completeness.json").read_text(encoding="utf-8"))
    files = {n: zipfile.ZipFile(sim / "export.zip").read(n) for n in zipfile.ZipFile(sim / "export.zip").namelist()}
    id_map = rows((sim / "private" / "id_map.csv").read_bytes())
    people = g["participants"]
    res = [p["result"] for p in people if p.get("result")]
    by_pid = {r["participation_id"]: r for r in res}
    acts = Counter(g["actions"])
    print("simulation: %d participants per channel, seed %s, fake recommender %s, %.0f s" % (
        g["per_channel"], g["seed"], g["fake_recommender"], g["seconds"]))

    # 1
    check("1 every participant ran without an error", not g["errors"] and len(res) == len(people),
          "; ".join("%s: %s" % (e["key"], e["error"]) for e in g["errors"][:5]))

    # 2
    started = len(res)
    completed = sum(1 for r in res if r["completed"])
    t = monitor["totals"]
    check("2a admin: started and completed", (t["started"], t["completed"]) == (started, completed)
          and (status["participations"], status["finished"]) == (started, completed),
          "monitor %s/%s, live %s/%s, generator %s/%s" % (t["started"], t["completed"], status["participations"],
                                                       status["finished"], started, completed))
    model_ids = list(g.get("model_ids") or ["s", "t"])
    all_orders = {" → ".join(o) for o in itertools.permutations(model_ids)}
    want_order = Counter(" → ".join(model_ids[i] for i in r["approach_order"]) for r in res if r["approach_order"])
    got_order = Counter()
    got_channel = Counter()
    for row in monitor["slots"]:
        got_order[row["order"]] += row["total"]
        got_channel[row["channel"]] += row["total"]
    check("2b admin: by order (every order used)", got_order == want_order and set(want_order) == all_orders,
          "monitor %s, generator %s" % (dict(got_order), dict(want_order)))
    want_channel = Counter(r["channel"] for r in res)
    check("2c admin: by channel", got_channel == want_channel, "monitor %s, generator %s" % (dict(got_channel), dict(want_channel)))
    done_by_channel = Counter(r["channel"] for r in res if r["completed"])
    got_done = Counter()
    for row in monitor["slots"]:
        got_done[row["channel"]] += row["completed"]
    check("2d admin: completed by channel", got_done == done_by_channel, "%s vs %s" % (dict(got_done), dict(done_by_channel)))

    # 3
    flagged = {r["participation_id"] for r in completeness if not r["complete"]}
    dropouts = {p["result"]["participation_id"] for p in people if p["dropout"] and p.get("result")}
    check("3 completeness flags exactly the dropouts", flagged == dropouts,
          "flagged %d, dropouts %d, extra %s, missed %s" % (len(flagged), len(dropouts), sorted(flagged - dropouts)[:5],
                                                          sorted(dropouts - flagged)[:5]))

    # 4
    blob = b"".join(files.values())
    secrets = [p["pid"] for p in people if p["pid"]] + [p["session_id"] for p in people if p["session_id"]]
    secrets += [r["participant_code"] for r in res if r.get("participant_code")]
    leaked = [s for s in secrets if s and s.encode() in blob]
    check("4a export holds no Prolific ID, session ID or direct code", not leaked, "%d leaked" % len(leaked))
    part_rows = {r["participant_code"]: r for r in rows(files["participants.csv"])}
    ok_map, detail = True, []
    map_by_pid = {r["prolific_pid"]: r for r in id_map if r["prolific_pid"]}
    map_by_direct = {r["direct_code"]: r for r in id_map if r["direct_code"]}
    for p in people:
        r = p.get("result")
        if not r:
            continue
        m = map_by_pid.get(p["pid"]) if p["channel"] == "prolific" else map_by_direct.get(r.get("participant_code"))
        if m is None or m["participant_code"] not in part_rows:
            ok_map = False
            detail.append("%s: not in the map" % p["key"])
            continue
        row = part_rows[m["participant_code"]]
        finished = bool((row.get("finished_at") or "").strip())
        if row["channel"] != p["channel"] or finished != r["completed"] or (
                p["channel"] == "prolific" and m["prolific_session_id"] != p["session_id"]):
            ok_map = False
            detail.append("%s: map row disagrees" % p["key"])
    check("4b the ID map matches the generator (every participant, channel, completion, session id)",
          ok_map and len(id_map) == len(res), "; ".join(detail[:5]) or "%d rows" % len(id_map))

    # 5
    events = rows(files["events.csv"])
    got = Counter(e["type"] for e in events)
    want = {
        "study-started": acts["join"],
        "approach-order-assigned": acts["join"],
        "elicitation-completed": acts["elicitation"],
        "approach-started": acts["block-start"],
        "goal-text": acts["goal"],
        "recommendations-shown": acts["steering-page"] + acts["adjust"],
        # the exposure record (2026-12-13): one per slider screen (every page build and list request of a slider block)
        "sliders-shown": (g.get("sliders") or {}).get("screens", 0),
        "preferences-approved": acts["approve"],
        "block-finished-early": acts["early-finish"],
        "feature-adjustment": acts["adjust"],
        "text-steering-parsed": acts["text-requests"],
        "approach-complete": acts["next-phase"],
        "approach-questionnaire": acts["block-questionnaire"],
        "final-questionnaire": acts["final-questionnaire"],
        "study-complete": acts["final-questionnaire"],
        "completeness-checked": acts["final-questionnaire"],
        "ui-event": acts["second-tab-ui-event"],
        "example-mark": acts["example-marks"],
        "example-steering-applied": acts["c-requests"],
    }
    want = {k: v for k, v in want.items() if v}
    diff = {k: (got.get(k, 0), v) for k, v in want.items() if got.get(k, 0) != v}
    extra = {k: v for k, v in got.items() if k not in want}
    check("5a every event type has its expected count", not diff and not extra,
          "got vs want %s; unexpected %s" % (diff, extra))
    no_match = sum(1 for e in events if e["type"] == "text-steering-parsed" and json.loads(e["payload"]).get("changed") is False)
    check("5b requests that found nothing are logged as unchanged", no_match == acts["text-no-match"],
          "%d vs %d" % (no_match, acts["text-no-match"]))
    replayed = sum(1 for e in events if e["replayed"].lower() == "true")
    dbe = g["db_error"]
    check("5c the injected DB error went to the outbox and was replayed",
          dbe["fired"] == 1 and dbe["outbox_backlog_before_replay"] >= 1 and dbe["replay"]["inserted"] >= 1
          and replayed >= 1 and status["outbox_backlog"] == 0, "%s; replayed rows %d" % (dbe, replayed))
    seq_ok = True
    by_code = {}
    for e in events:
        by_code.setdefault(e["participant_code"], []).append(int(e["seq"]))
    for seqs in by_code.values():
        if sorted(seqs) != list(range(1, len(seqs) + 1)):
            seq_ok = False
    check("5d no lost writes: every participant's event sequence is gap-free (two tabs included)", seq_ok)
    lists = [json.loads(e["payload"]) for e in events if e["type"] == "recommendations-shown"]
    adjust = [json.loads(e["payload"]) for e in events if e["type"] == "feature-adjustment"]
    n_idle = sum(1 for x in lists if x.get("no_steering") is True)
    n_flag = sum(1 for x in lists if x.get("no_steering") in (True, False))
    check("5e a round without change is flagged (no_steering) and nothing else is",
          n_idle == acts["no-steering-rounds"] and n_flag == len(lists)
          and sum(1 for x in adjust if x.get("steering_changed") is False) == acts["no-steering-rounds"],
          "%d lists flagged, generator %d rounds without change; %d of %d lists carry the flag" % (
              n_idle, acts["no-steering-rounds"], n_flag, len(lists)))
    r11_bad = []
    for x in lists:
        if "replaced_share" not in x:
            continue  # the first list of a block follows no request
        ids = [it["movie_id"] for it in x["items"]]
        want = round(sum(1 for m in ids if m not in set(x.get("list_without_step") or [])) / len(ids), 4) if ids else 0.0
        if x["replaced_share"] != want or (x.get("no_steering") and x["replaced_share"] != 0.0) or not 0 <= want <= 1:
            r11_bad.append(x.get("recommendation_set_id"))
    n_r11 = sum(1 for x in lists if "replaced_share" in x)
    check("5g R11: replaced_share on every list after a request (0.0 after a round without change), equal to the "
          "share of the list not in list_without_step", not r11_bad and n_r11 == acts["adjust"],
          "%d lists carry it, %d requests; inconsistent %s" % (n_r11, acts["adjust"], r11_bad[:5]))
    check_slider_pool(g, files, events, adjust)
    check_starting_list(events)
    check_early_finish(people, id_map, events, int(g.get("num_iterations") or 3))
    if "t" in model_ids:
        check_text_requests_add_up(events)
    if "c" in model_ids:
        steps = [json.loads(e["payload"]) for e in events if e["type"] == "example-steering-applied"]
        marked = sum(len(x.get("more_movie_ids") or []) + len(x.get("less_movie_ids") or []) for x in steps)
        norms_ok = all(abs(x["step_norm"] - (x["step_norm_group"] if (x["more_movie_ids"] or x["less_movie_ids"]) else 0))
                       < 1e-9 for x in steps)
        check("5f condition C: one example-steering-applied per request, one full step per marked request",
              len(steps) == acts["c-requests"] and norms_ok and marked > 0
              and all(x["kind"] in ("more-minus-less", "more-minus-all", "all-minus-less", "none") for x in steps),
              "%d requests, %d marked movies acting" % (len(steps), marked))

    # 6
    sys.path.insert(0, str(THESIS))
    analysis_ok = False
    try:
        from study.analysis import analyse, load
        analysis_ok = True
    except ImportError as exc:
        check("6 study/analysis is importable", False, str(exc))
    if analysis_ok and len(model_ids) > 2:
        check_threeway_analysis(g, people, files, started, load)
    elif analysis_ok:
        data = load.parse(files)
        valid, completers, lines, counts = analyse.population(data["participants"], ("s", "t"), {})
        finishers = [p for p in people if p["dropout"] is None]
        check("6a analysis: starts, duplicates, completers",
              (counts["starts"], counts["dups"], counts["completers"]) == (started, 0, len(finishers)),
              "analysis %s, generator starts %d completers %d" % (counts, started, len(finishers)))
        want_stage = Counter(g["stage_of_dropout"][p["dropout"]] for p in people if p["dropout"])
        got_stage = Counter(analyse.dropout_stage(p) for p in data["participants"] if not p.finished)
        check("6b analysis: dropout by stage", got_stage == want_stage, "%s vs %s" % (dict(got_stage), dict(want_stage)))
        rows6 = analyse.make_rows(completers)
        res6 = analyse.confirmatory(rows6)
        k1 = sum(1 for r in rows6 if r["forced"]["f1_preference"] == "s")
        got_k = {f: v["k"] for f, v in res6.items()}
        got_k["f1_preference"] = k1
        want_k = {f: sum(1 for p in finishers if p["choose_s"][f]) for f in g["shares"]}
        check("6c analysis: exact S counts per forced choice (all completers)", got_k == want_k,
              "analysis %s, generator %s (n = %d)" % (got_k, want_k, len(rows6)))
        shares = {f: round(want_k[f] / len(finishers), 3) for f in want_k}
        check("6d generator shares are the planned ones", all(abs(shares[f] - g["shares"][f]) <= 0.5 / len(finishers) + 1e-9
                                                              for f in shares), str(shares))
        print("INFO  valid participants in the primary population: %d (the time rule excludes simulated participants: "
              "they finish in seconds)" % counts["valid"])

    # 7
    pro = [r for r in res if r["completed"] and r["channel"] == "prolific"]
    direct = [r for r in res if r["completed"] and r["channel"] == "direct"]
    check("7a the Prolific redirect carries the completion code", pro and all(r.get("finish_redirect") for r in pro),
          "%d of %d" % (sum(1 for r in pro if r.get("finish_redirect")), len(pro)))
    check("7b direct finishers see their participant code and no Prolific redirect",
          direct and all(r.get("finish_shows_code") and not r.get("finish_redirect") for r in direct),
          "%d of %d" % (sum(1 for r in direct if r.get("finish_shows_code")), len(direct)))

    # 8
    if len(model_ids) > 2:
        check_ranks_in_export(people, files, id_map, model_ids)

    # 9
    check_block_summaries_and_order(people, files, id_map, model_ids, int(g.get("num_iterations") or 3))

    n_fail = results.count(False)
    print("SIMULATION CHECK: %s (%d of %d criteria passed)" % ("PASS" if not n_fail else "FAIL", len(results) - n_fail, len(results)))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
