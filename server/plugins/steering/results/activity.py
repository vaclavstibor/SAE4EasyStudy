"""What the participants did in each approach, from the event log (2026-11-28).

The results page's per-approach figures. Every number is counted from the study's ``study_event`` rows (the server's
events; test and withdrawn participations are left out), grouped by the approach's id (``s``, ``t``, ``c``: the
condition, whatever its position in the participant's order). The typed audit tables are not used here: the click
condition writes no ``sae_example_steering`` rows, the text bridge no ``sae_text_steering_match`` rows, and the slider
rows exist only when the page sends its control state.

Words as the participant met them: a block has the first list, a round of steering after each of the first
``num_iterations`` lists and the final list; a round's request is "Get Recommendations"; S moves sliders and searches
concepts, T sends text requests, C marks movies "More like this" / "Less like this".
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional

from server.platform.eventlog.export import block_seconds
from server.platform.eventlog.models import StudyEvent

BLOCK_TYPES = (
    "approach-started", "approach-complete", "recommendations-shown", "preferences-approved", "movie-feedback",
    "feature-adjustment", "feature-search", "global-reset", "text-steering-parsed", "example-mark",
    "example-steering-applied", "text-clause-removed", "block-finished-early",
)


def _mean(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def _ratio(num, den) -> Optional[float]:
    return round(num / den, 4) if den else None


def study_events(user_study_id: int, excluded: List[int]) -> Dict[int, List[StudyEvent]]:
    """{participation_id: its server events of the blocks, in sequence order} (flagged participations left out)."""
    q = StudyEvent.query.filter(
        StudyEvent.study_id == user_study_id, StudyEvent.source == "server", StudyEvent.type.in_(BLOCK_TYPES)
    )
    if excluded:
        q = q.filter(StudyEvent.participation_id.notin_(excluded))
    out: Dict[int, List[StudyEvent]] = defaultdict(list)
    for row in q.order_by(StudyEvent.participation_id, StudyEvent.seq).all():
        out[row.participation_id].append(row)
    return out


def _blocks(events: List[StudyEvent]) -> Dict[int, List[StudyEvent]]:
    blocks: Dict[int, List[StudyEvent]] = defaultdict(list)
    for e in events:
        if e.approach_index is not None:
            blocks[e.approach_index].append(e)
    return blocks


def block_activity(events: List[StudyEvent]) -> Dict[str, float]:
    """The counts of one block (one participant in one approach)."""
    c: Counter = Counter()
    on_screen: List = []
    selected_per_list: List[int] = []
    for e in events:
        t, p = e.type, (e.payload or {})
        if t == "approach-started":
            c["started"] = 1
        elif t == "approach-complete":
            c["finished"] = 1
            # 2026-12-01: a block can end before its last round; rounds_used = the list requests it sent
            c["early_finished"] = int(bool(p.get("finished_early")))
            if p.get("rounds_used") is not None:
                c["rounds_used"] = int(p["rounds_used"])
                c["rounds_used_blocks"] = 1
        elif t == "recommendations-shown":
            c["lists"] += 1
            on_screen = [it.get("movie_id") for it in p.get("items") or [] if isinstance(it, dict)]
        elif t == "preferences-approved":
            # the selection confirmed on the list on screen (the page sends every movie selected in the block)
            liked = {m for m in p.get("liked_movies") or []}
            selected_per_list.append(len(liked & set(on_screen)))
        elif t == "movie-feedback":
            c["selections" if p.get("action") == "like" else "selections_undone"] += 1
        elif t == "feature-adjustment":
            c["rounds"] += 1
            if p.get("steering_changed") is False:
                c["rounds_without_change"] += 1
            sent = p.get("raw_cluster_adjustments") or {}
            c["sliders_moved"] += sum(1 for v in sent.values() if _nonzero(v))
            c["search_concepts_moved"] += sum(
                1 for s in p.get("control_state") or [] if s.get("source") == "search" and _nonzero(s.get("delta"))
            )
        elif t == "feature-search":
            c["searches"] += 1
        elif t == "global-reset":
            c["requests_removed" if p.get("scope") == "text-request" else "resets"] += 1
        elif t == "text-clause-removed":
            c["requests_removed"] += 1
        elif t == "text-steering-parsed":
            c["text_found_nothing" if p.get("changed") is False else "text_applied"] += 1
        elif t == "example-mark":
            c["mark_clicks"] += 1
            if p.get("direction") == 0:
                c["marks_removed"] += 1
        elif t == "example-steering-applied" and ("more_movie_ids" in p or "less_movie_ids" in p):
            more, less = len(p.get("more_movie_ids") or []), len(p.get("less_movie_ids") or [])
            c["c_requests"] += 1
            c["c_more"] += more
            c["c_less"] += less
            c["c_without_marks"] += int(more + less == 0)
        if t in ("feature-adjustment", "text-steering-parsed", "example-steering-applied") and p.get("changed") is not False:
            for row in feature_rows(p, t):
                c[_STATUS_COUNTER.get(row.get("name_status"), "feature_uses_study")] += 1
    c["selected_confirmed"] = sum(selected_per_list)
    c["confirmations"] = len(selected_per_list)
    return dict(c)


#: ``name_status`` of a logged feature row -> the counter of ``block_activity`` (the feature trace, service/audit.py)
_STATUS_COUNTER = {"study_catalogue": "feature_uses_study", "limited_evidence": "feature_uses_outside",
                   "unnamed": "feature_uses_unnamed"}


def feature_rows(p: dict, event_type: str) -> list:
    """The feature rows an action's event names, one per (action, feature): S the sliders moved (``features``), T the
    features of the request's own clauses (``text_bridge.clauses[].code``), C the features of the request's code
    (``code``, an explanation of the direct latent step). Rows carry ``feature`` and ``name_status`` only with the
    intervention-aware catalogues; none without."""
    if event_type == "feature-adjustment":
        rows = p.get("features")
    elif event_type == "text-steering-parsed":
        tb = p.get("text_bridge") if isinstance(p.get("text_bridge"), dict) else {}
        rows = [c for clause in tb.get("clauses") or [] if isinstance(clause, dict) for c in clause.get("code") or []]
    elif event_type == "example-steering-applied":
        rows = p.get("code")
    else:
        rows = None
    return [r for r in rows or [] if isinstance(r, dict) and r.get("feature") is not None]


def _nonzero(v) -> bool:
    try:
        return abs(float(v)) > 1e-9
    except (TypeError, ValueError):
        return False


def per_condition(user_study_id: int, config_models: List[dict], excluded: List[int], num_iterations: int = 3) -> dict:
    """{approach_id: figures} in config order (see the module docstring for the words)."""
    by_part = study_events(user_study_id, excluded)
    acc: Dict[str, Counter] = defaultdict(Counter)
    lists_in_finished: Dict[str, List[int]] = defaultdict(list)
    seconds_finished: Dict[str, List[float]] = defaultdict(list)
    for events in by_part.values():
        secs = block_seconds([
            {"approach_index": e.approach_index, "server_ts": e.server_ts, "type": e.type, "iteration": e.iteration}
            for e in events
        ])
        for idx, block in _blocks(events).items():
            approach_id = next((e.approach_id for e in block if e.approach_id), None)
            if approach_id is None:
                continue
            a = block_activity(block)
            acc[approach_id].update(a)
            if a.get("finished"):
                lists_in_finished[approach_id].append(a.get("lists", 0))
                if secs.get(idx) is not None:
                    seconds_finished[approach_id].append(secs[idx])
    out = {}
    ids = [str(m.get("id") or "approach_%d" % (i + 1)) for i, m in enumerate(config_models)]
    for approach_id in ids + [a for a in acc if a not in ids]:
        a = acc.get(approach_id, Counter())
        model = next((m for m in config_models if str(m.get("id")) == approach_id), {})
        started = a.get("started", 0)
        out[approach_id] = {
            "label": model.get("name") or approach_id,
            "steering_mode": model.get("steering_mode"),
            "started": started,
            "finished": a.get("finished", 0),
            "lists": a.get("lists", 0),
            "lists_per_finished_block": _mean(lists_in_finished.get(approach_id, [])),
            "expected_lists_per_block": int(num_iterations) + 1,
            "early_finished": a.get("early_finished", 0),
            "rounds_used_per_finished_block": _ratio(a.get("rounds_used", 0), a.get("rounds_used_blocks", 0)),
            "selected_per_list": _ratio(a.get("selected_confirmed", 0), a.get("confirmations", 0)),
            "selections": a.get("selections", 0),
            "selections_undone": a.get("selections_undone", 0),
            "rounds": a.get("rounds", 0),
            "rounds_without_change": a.get("rounds_without_change", 0),
            "minutes_per_finished_block": _ratio(sum(seconds_finished.get(approach_id, [])) / 60.0,
                                                 len(seconds_finished.get(approach_id, []))),
            "resets": a.get("resets", 0),
            # the feature trace: features used by the actions, by where their name stands (S moved sliders, T the request's
            # code features, C the request's code features); zero without the intervention-aware catalogues
            "feature_uses_study": a.get("feature_uses_study", 0),
            "feature_uses_outside": a.get("feature_uses_outside", 0),
            "feature_uses_unnamed": a.get("feature_uses_unnamed", 0),
            # S
            "sliders_moved": a.get("sliders_moved", 0),
            "sliders_moved_per_participant": _ratio(a.get("sliders_moved", 0), started),
            "searches": a.get("searches", 0),
            "search_concepts_moved": a.get("search_concepts_moved", 0),
            # T
            "text_applied": a.get("text_applied", 0),
            "text_found_nothing": a.get("text_found_nothing", 0),
            "requests_removed": a.get("requests_removed", 0),
            "text_applied_per_participant": _ratio(a.get("text_applied", 0), started),
            # C
            "c_requests": a.get("c_requests", 0),
            "c_more": a.get("c_more", 0),
            "c_less": a.get("c_less", 0),
            "c_without_marks": a.get("c_without_marks", 0),
            "c_more_per_participant": _ratio(a.get("c_more", 0), started),
            "c_less_per_participant": _ratio(a.get("c_less", 0), started),
            "c_more_per_round": _ratio(a.get("c_more", 0), a.get("c_requests", 0)),
            "c_less_per_round": _ratio(a.get("c_less", 0), a.get("c_requests", 0)),
            "mark_clicks": a.get("mark_clicks", 0),
            "marks_removed": a.get("marks_removed", 0),
        }
    return out


def concept_tables(user_study_id: int, excluded: List[int]) -> Dict[str, dict]:
    """{approach_id: {"kind", "rows"}}: S the concepts the sliders moved (moves, mean |change|), T the concepts in the
    text requests' SAE codes, C the concepts in the marks' SAE codes (requests, mean weight)."""
    by_part = study_events(user_study_id, excluded)
    moves: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    codes: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    meta: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for events in by_part.values():
        for e in events:
            p, a = e.payload or {}, e.approach_id
            if a is None:
                continue
            for row in feature_rows(p, e.type):  # the feature number and where the name stands, per row label
                meta[a][str(row.get("label") or row.get("atom_id"))] = {"feature": int(row["feature"]),
                                                                       "name_status": row.get("name_status")}
            if e.type == "feature-adjustment":
                labels = {str(d.get("cluster_id")): d.get("label") for d in p.get("cluster_details") or []}
                for cid, v in (p.get("raw_cluster_adjustments") or {}).items():
                    if _nonzero(v):
                        moves[a][labels.get(str(cid)) or str(cid)].append(abs(float(v)))
            elif e.type == "text-steering-parsed" and p.get("changed") is not False:
                tb = p.get("text_bridge") if isinstance(p.get("text_bridge"), dict) else {}
                per_label: Dict[str, float] = defaultdict(float)
                for c in tb.get("code") or []:
                    per_label[str(c.get("label") or c.get("atom_id"))] += float(c.get("coef") or 0.0)
                if not per_label:  # the older text methods: the matched concepts
                    for f in p.get("features") or []:
                        per_label[str(f.get("label") or f.get("id"))] += float(f.get("weight") or 0.0)
                for label, w in per_label.items():
                    codes[a][label].append(w)
            elif e.type == "example-steering-applied" and p.get("code"):
                per_label = defaultdict(float)
                for c in p.get("code") or []:
                    per_label[str(c.get("label") or c.get("atom_id"))] += float(c.get("coef") or 0.0)
                for label, w in per_label.items():
                    codes[a][label].append(w)
    out: Dict[str, dict] = {}
    for a, rows in moves.items():
        out[a] = {"kind": "slider-moves", "rows": sorted(
            ({"label": k, "n": len(v), "mean_abs_change": round(sum(v) / len(v), 4), **meta[a].get(k, {})}
             for k, v in rows.items()),
            key=lambda r: (-r["n"], -r["mean_abs_change"], r["label"]))[:20]}
    for a, rows in codes.items():
        out.setdefault(a, {"kind": "codes", "rows": []})
        out[a]["kind"] = "codes"
        out[a]["rows"] = sorted(
            ({"label": k, "n": len(v), "mean_weight": round(sum(v) / len(v), 4), **meta[a].get(k, {})}
             for k, v in rows.items()),
            key=lambda r: (-r["n"], -abs(r["mean_weight"]), r["label"]))[:20]
    return out


def rank_summary(user_study_id: int, excluded: List[int]) -> Dict[str, Dict[str, dict]]:
    """{criterion: {approach_id: {"mean_rank", "ranked_first", "n"}}} from the final page's ranks mapped back to the
    approaches (rank_conditions of the final-questionnaire event; the first submission per participant)."""
    q = StudyEvent.query.filter(StudyEvent.study_id == user_study_id, StudyEvent.type == "final-questionnaire")
    if excluded:
        q = q.filter(StudyEvent.participation_id.notin_(excluded))
    seen, ranks = set(), defaultdict(lambda: defaultdict(list))
    for e in q.order_by(StudyEvent.participation_id, StudyEvent.seq).all():
        if e.participation_id in seen:
            continue
        seen.add(e.participation_id)
        for crit, per in ((e.payload or {}).get("rank_conditions") or {}).items():
            for a, r in (per or {}).items():
                if isinstance(r, int):
                    ranks[crit][a].append(r)
    return {crit: {a: {"mean_rank": round(sum(v) / len(v), 4), "ranked_first": sum(1 for r in v if r == 1),
                       "n": len(v)} for a, v in per.items()} for crit, per in ranks.items()}
