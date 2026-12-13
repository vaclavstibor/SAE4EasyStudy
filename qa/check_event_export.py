"""Assertions on the anonymised event export of a QA walkthrough (pure, no browser).

``walkthrough.py --check-events`` downloads ``/eventlog/admin/export/<guid>`` after the
walk and calls ``check_export``; ``tests/platform/test_qa_event_export_check.py`` runs the
same function on a synthetic export, so the rules are tested without the Mac.
"""

import csv
import io
import json
import zipfile
from collections import Counter


def check_export(
    zip_bytes,
    *,
    approaches,
    iterations,
    approach_questionnaires=True,
    final_questionnaire=True,
    goals=False,
    text_requests=0,
    forced_choices=None,
    ranks=None,
    example_marks=0,
    c_requests=0,
    no_change_lists=None,
    text_clause_removals=None,
    early_finishes=None,
    max_rounds_run=None,
    feature_trace=False,
):
    """Return ``(counts_by_type, problems)`` for a one-participant export.

    ``goals``: the study asks for a goal before each block (one ``goal-text`` per approach).
    ``text_requests``: text requests the walk made (at least that many ``text-steering-parsed``).
    ``forced_choices``: ``{"choices": {field: label}, "label_to_condition": {label: id}}``;
    the export must map each A/B answer back to the condition (``forced_choice_conditions``).
    ``ranks``: ``{"choices": {criterion: "ABC" (best first)}, "label_to_condition": {label: id}}`` (three-way final
    page): ``rank_conditions`` must hold the same rankings in condition ids, ``rank_pairwise`` agree with them.
    ``example_marks`` / ``c_requests``: marks clicked and Get Recommendations in the click block (one
    ``example-mark`` per mark, one ``example-steering-applied`` per request). ``no_change_lists``: lists that followed
    a round without change (exactly that many ``recommendations-shown`` with ``no_steering`` true); then every list
    with ``replaced_share`` must agree with its ``list_without_step`` (R11) and be 0.0 after a round without change.
    ``early_finishes``: blocks the walk finished early (2026-12-01): one ``block-finished-early`` each, in round 2 with
    one list request behind it, a block summary with ``finished_early`` true and ``rounds_used`` 1, and every other
    block's summary says false and the study's rounds. ``max_rounds_run``: the rounds the walk ran at most (the lists
    owed by ``recommendations-shown`` then follow it). ``feature_trace`` (2026-12-13, intervention-aware catalogue): every
    action of the export can be traced to its SAE features (``check_feature_trace``).
    Always (2026-11-28): every block's summary (``approach-complete``: final_liked_count, final_liked_movie_ids) is the
    selection confirmed last in the block, the final list's included; the order stored at the start (``study-started``)
    is the order of ``approach-order-assigned`` and of the blocks run.
    """
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    manifest = json.loads(zf.read("manifest.json"))
    events = [json.loads(line) for line in zf.read("events.jsonl").decode().splitlines() if line]
    counts = Counter(e["type"] for e in events)
    problems = []

    def expect(name, ok, detail=""):
        if not ok:
            problems.append("%s %s" % (name, detail))

    expect("export version", manifest.get("export_version") == 1, str(manifest.get("export_version")))
    expect("anonymised", manifest.get("anonymised") is True)
    expect("study-started", counts["study-started"] == 1, "got %d" % counts["study-started"])
    expect("elicitation-completed", counts["elicitation-completed"] == 1)
    expect("approach-started", counts["approach-started"] == approaches, "got %d" % counts["approach-started"])
    expect("approach-complete", counts["approach-complete"] == approaches, "got %d" % counts["approach-complete"])
    owed = approaches * (int(max_rounds_run) if max_rounds_run else iterations)
    expect(
        "recommendations-shown",
        counts["recommendations-shown"] >= owed,
        "got %d, need >= %d" % (counts["recommendations-shown"], owed),
    )
    if approach_questionnaires:
        expect("approach-questionnaire", counts["approach-questionnaire"] == approaches)
    if final_questionnaire:
        expect("final-questionnaire", counts["final-questionnaire"] == 1)
    if goals:
        expect("goal-text", counts["goal-text"] == approaches, "got %d, need one per approach" % counts["goal-text"])
    if text_requests:
        expect("text-steering-parsed", counts["text-steering-parsed"] >= text_requests,
               "got %d, the walk made %d requests" % (counts["text-steering-parsed"], text_requests))
    if text_clause_removals is not None:
        expect("text-clause-removed", counts["text-clause-removed"] == text_clause_removals,
               "got %d, the walk removed %d clause chips" % (counts["text-clause-removed"], text_clause_removals))
    # text bridge (2026-12-01): every apply carries the block's state after it, every list the clauses that acted
    for e in events:
        p = e.get("payload") or {}
        if e["type"] == "text-steering-parsed" and p.get("changed") is not False and p.get("text_bridge"):
            expect("text request state", isinstance(p.get("requests"), dict) and "acting_after" in p["requests"],
                   "seq %s" % e.get("seq"))
        if e["type"] == "feature-adjustment" and p.get("text_requests") is not None:
            expect("clauses that acted", isinstance(p["text_requests"].get("acted"), list), "seq %s" % e.get("seq"))
    if early_finishes is not None:
        expect("block-finished-early", counts["block-finished-early"] == early_finishes,
               "got %d, the walk finished %d blocks early" % (counts["block-finished-early"], early_finishes))
        for e in events:
            p = e.get("payload") or {}
            if e["type"] == "block-finished-early":
                expect("early finish round", p.get("round") == 2 and p.get("rounds_used") == 1 and p.get("max_rounds") == iterations,
                       "seq %s: %s" % (e.get("seq"), p))
            if e["type"] == "approach-complete":
                early = any(x["type"] == "block-finished-early" and x.get("approach_index") == e.get("approach_index")
                            for x in events)
                expect("approach-complete finished_early", p.get("finished_early") is early and p.get("rounds_used") == (
                    1 if early else iterations), "block %s: %s" % (e.get("approach_index"), p))
    if forced_choices:
        finals = [e for e in events if e["type"] == "final-questionnaire"]
        payload = finals[0]["payload"] if finals else {}
        mapped = payload.get("forced_choice_conditions") or {}
        expect("forced_choice_conditions", set(mapped) == set(forced_choices["choices"]), str(mapped))
        for field, label in forced_choices["choices"].items():
            want = forced_choices["label_to_condition"].get(label)
            expect("forced choice %s" % field, mapped.get(field) == want,
                   "answer %s should map to %s, export says %s" % (label, want, mapped.get(field)))
        expect("label_to_condition", sorted((payload.get("label_to_condition") or {}).values())
               == sorted(forced_choices["label_to_condition"].values()), str(payload.get("label_to_condition")))
    if ranks:
        finals = [e for e in events if e["type"] == "final-questionnaire"]
        payload = finals[0]["payload"] if finals else {}
        l2c = ranks["label_to_condition"]
        got = payload.get("rank_conditions") or {}
        for field, order in ranks["choices"].items():
            want = {l2c.get(label): place for place, label in enumerate(order, start=1)}
            expect("ranking %s" % field, got.get(field) == want, "want %s, export says %s" % (want, got.get(field)))
            pairs = (payload.get("rank_pairwise") or {}).get(field) or {}
            for key, winner in pairs.items():
                a, b = key.split("_vs_")
                expect("pairwise %s %s" % (field, key), winner == (a if want.get(a, 9) < want.get(b, 9) else b), str(pairs))
        expect("label_to_condition", payload.get("label_to_condition") == l2c, str(payload.get("label_to_condition")))
    if example_marks:
        expect("example-mark", counts["example-mark"] == example_marks,
               "got %d, the walk clicked %d" % (counts["example-mark"], example_marks))
    if c_requests:
        expect("example-steering-applied", counts["example-steering-applied"] == c_requests,
               "got %d, the walk made %d requests in the click block" % (counts["example-steering-applied"], c_requests))
    if no_change_lists is not None:
        idle = sum(1 for e in events if e["type"] == "recommendations-shown" and e["payload"].get("no_steering") is True)
        expect("no_steering", idle == no_change_lists,
               "%d lists flagged, the walk saw %d rounds without change" % (idle, no_change_lists))
        # R11: every list that follows a request carries replaced_share, consistent with list_without_step
        for e in events:
            pay = e["payload"] if e["type"] == "recommendations-shown" else None
            if not pay or "no_steering" not in pay or "replaced_share" not in pay:
                continue
            ids = [it.get("movie_id") for it in pay.get("items") or []]
            want = round(sum(1 for m in ids if m not in set(pay.get("list_without_step") or [])) / len(ids), 4) if ids else 0.0
            expect("replaced_share", pay["replaced_share"] == want and (not pay["no_steering"] or want == 0.0),
                   "list %s: %s vs %s" % (pay.get("recommendation_set_id"), pay["replaced_share"], want))
        after_request = sum(1 for e in events if e["type"] == "recommendations-shown" and "replaced_share" in e["payload"])
        expect("replaced_share on every list after a request", after_request >= no_change_lists, str(after_request))
    expect("study-complete", counts["study-complete"] == 1)
    expect("completeness-checked", counts["completeness-checked"] == 1)
    expect("ui.click", counts["ui.click"] > 0, "no control clicks were recorded")
    expect("page.lifecycle", counts["page.lifecycle"] > 0)
    expect("net.request", counts["net.request"] > 0)
    expect("net.request/response", abs(counts["net.request"] - counts["net.response"]) <= 3,
           "%d requests vs %d responses" % (counts["net.request"], counts["net.response"]))
    expect("client.error", counts["client.error"] == 0, "browser errors were logged")
    by_participant = {}
    for e in events:
        by_participant.setdefault(e["participant_code"], []).append(e)
    for code, evs in by_participant.items():
        seqs = sorted(e["seq"] for e in evs)
        expect("seq gap-free", seqs == list(range(1, len(seqs) + 1)), "participant %s" % code)
        ids = [e["event_id"] for e in evs]
        expect("event_id unique", len(ids) == len(set(ids)), "participant %s" % code)
        # 2026-11-28: a block's summary is the selection confirmed last in it (the final list's included) ...
        last = {}
        for e in sorted(evs, key=lambda x: x["seq"]):
            pay = e.get("payload") or {}
            if e["type"] == "preferences-approved":
                last[e.get("approach_index")] = sorted({int(m) for m in pay.get("liked_movies") or []})
            elif e["type"] == "approach-complete" and e.get("approach_index") in last:
                confirmed = last[e.get("approach_index")]
                expect("final_liked_count", pay.get("final_liked_count") == len(confirmed)
                       and sorted(pay.get("final_liked_movie_ids") or []) == confirmed,
                       "block %s: summary %s %s, last confirmed %s" % (e.get("approach_index"), pay.get("final_liked_count"),
                                                                     pay.get("final_liked_movie_ids"), confirmed))
        # ... and the order stored at the start is the order assigned and the order of the blocks run
        started = [e["payload"] for e in evs if e["type"] == "study-started"]
        assigned = [e["payload"] for e in evs if e["type"] == "approach-order-assigned"]
        if started and assigned:
            run_names = [e["payload"].get("approach_name") for e in sorted(
                (x for x in evs if x["type"] == "approach-started"), key=lambda x: x.get("approach_index") or 0)]
            want = assigned[0].get("effective_order") or []
            expect("stored order", started[0].get("approach_order") == assigned[0].get("approach_order")
                   and started[0].get("effective_order") == want and run_names == want[:len(run_names)],
                   "study-started %s, approach-order-assigned %s, blocks run %s" % (
                       started[0].get("effective_order"), want, run_names))
    if feature_trace:
        problems.extend(check_feature_trace(events))
    expect("outbox", not any(e["replayed"] for e in events), "some events came through the outbox")
    rows = list(csv.DictReader(io.StringIO(zf.read("participants.csv").decode())))
    expect("participants", len(rows) >= 1)
    expect("timing columns", rows and "block_s" in rows[0] and "time_excluded" in rows[0],
           "participants.csv lacks block_s / time_excluded")
    expect("complete", all(r["complete"] == "true" for r in rows), "completeness verdict is not true")
    return dict(counts), problems


# -- the feature trace (2026-12-13) ---------------------------------------------------------------------------------------
# Requirement: from the exported events alone (no model, no recomputation) an analyst lists, for every action, its approach,
# round and kind, every SAE feature that built the step (the decoder row, as an integer) with its signed coefficient, the
# name shown on the screen and the plain name, and whether the feature is in the study catalogue, outside it (limited naming
# evidence) or unnamed; and per study the names catalogue (slider_pool, catalogue, file, SHA-256) and the SAE model id.

STATUSES = ("study_catalogue", "limited_evidence", "unnamed")
STUDY_KEYS = ("sae_model_id", "slider_pool", "catalogue", "catalogue_file", "catalogue_sha256")


def _row(r, coef=None):
    """One feature row in the analyst's words: feature number, coefficient, the name as shown, the plain name, status."""
    return {"feature": r.get("feature"), "coef": r.get("coef") if coef is None else coef, "shown_name": r.get("label"),
            "name": r.get("name"), "name_status": r.get("name_status")}


def study_identity(events):
    """The names catalogue and SAE of the study, from the first ``study-started`` event."""
    for e in events:
        if e["type"] == "study-started":
            p = e.get("payload") or {}
            return {k: p.get(k) for k in STUDY_KEYS + ("catalogue_controls", "named_features")}
    return {}


def trace_actions(events):
    """One entry per steering action of an export: ``{"seq", "approach_id", "round", "kind", "features": [...], ...}``.
    Kinds: ``slider-step`` (the sliders moved: coef = the value sent), ``text-request`` (per clause of the request: the code's
    features, coef signed by the clause), ``text-clause-removed`` (the whole code after the removal; ``bars`` the bars), ``example-mark`` (one mark;
    the bars after it), ``example-step`` (the request's marks, ``built_from_features`` False for the direct latent step; the
    features are those of the explanation bars), ``feature-search`` (the hits)."""
    out = []
    for e in sorted(events, key=lambda x: x.get("seq") or 0):
        t, p = e["type"], e.get("payload") or {}
        base = {"seq": e.get("seq"), "approach_id": e.get("approach_id"), "round": e.get("iteration"), "event": t}
        if t == "feature-adjustment" and p.get("features"):
            out.append({**base, "kind": "slider-step", "features": [{**_row(r), "control_id": r.get("control_id")} for r in p["features"]],
                        "acting": [_row(r) for r in p.get("acting_features") or []]})
        elif t == "text-steering-parsed" and p.get("changed") is not False and isinstance(p.get("text_bridge"), dict):
            rows = [{**_row(c), "clause": i, "sign": clause.get("sign")}
                    for i, clause in enumerate(p["text_bridge"].get("clauses") or [])
                    for c in clause.get("code") or [] if isinstance(c, dict)]
            out.append({**base, "kind": "text-request", "features": rows, "bars": [_row(b) for b in p.get("shown") or []]})
        elif t == "text-clause-removed":
            # the whole code of what acts after the removal (events before 2026-12-13 hold only the bars)
            out.append({**base, "kind": "text-clause-removed",
                        "features": [_row(c) for c in (p["code"] if "code" in p else p.get("shown") or [])],
                        "bars": [_row(b) for b in p.get("shown") or []]})
        elif t == "example-mark":
            out.append({**base, "kind": "example-mark", "movie_id": p.get("movie_id"), "direction": p.get("direction"),
                        "features": [_row(b) for b in p.get("shown") or []]})
        elif t == "example-steering-applied" and "step_built_from_features" in p:
            out.append({**base, "kind": "example-step", "built_from_features": p["step_built_from_features"],
                        "step_basis": p.get("step_basis"), "more": p.get("more_movie_ids"), "less": p.get("less_movie_ids"),
                        "features": [_row(c) for c in p.get("code") or []], "bars": [_row(b) for b in p.get("shown") or []]})
        elif t == "feature-search" and p.get("hits"):
            out.append({**base, "kind": "feature-search",
                        "features": [{**_row(h, h.get("score")), "shown_name": h.get("label")} for h in p["hits"]]})
    return out


def check_feature_trace(events):
    """Problems (a list of strings) of an export that cannot be traced: a step without its features, a feature without
    its number, a name or a status, an example step without the statement that it is not built from features, a study
    without its catalogue. Empty when the export meets the requirement."""
    problems = []
    ident = study_identity(events)
    for k in STUDY_KEYS:
        if not ident.get(k):
            problems.append("trace: study-started lacks %s" % k)
    for a in trace_actions(events):
        where = "seq %s (%s, %s)" % (a["seq"], a["approach_id"], a["kind"])
        if not a["features"] and a["kind"] not in ("text-clause-removed", "example-mark", "example-step"):
            problems.append("trace: %s names no feature" % where)
        for r in a["features"] + a.get("bars", []):
            if not isinstance(r.get("feature"), int) or (r.get("coef") is None and a["kind"] != "feature-search") \
                    or not r.get("shown_name") \
                    or r.get("name_status") not in STATUSES or (r["name_status"] != "unnamed" and not r.get("name")):
                problems.append("trace: %s has an untraceable row %s" % (where, r))
        if a["kind"] == "example-step" and a["built_from_features"] is not False and a["step_basis"] != "feature-code":
            problems.append("trace: %s does not say that the step is not built from features" % where)
    return problems
