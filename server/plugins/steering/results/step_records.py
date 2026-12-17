"""What the event log holds for one step, as small tables (the participant page's "Recorded for this step"; author,
2026-12-17: "I need to see that we recorded not only the names of a slider but also its features, collapsed, so that we
can do statistics on it").

``record(step, title_of)`` takes a step of ``results/steps.py`` (its ``type`` and ``payload``) and returns
``{"label", "facts": [[name, value]], "tables": [{"title", "columns", "rows", "note"?}]}`` or None for a step without a
record. Only what is in the event is shown: a missing field gives no fact and no column value, an empty table is left
out, and nothing is computed from other events. Numbers have three decimals; SAE feature numbers are always a column
of their own. Pure (no Flask, no database).

Which steps have a record: every steering step (a slider move, a concept search, the sliders offered, a text request, a
removed clause, a reset, an example mark, the list request of each approach), every list (its recommendation set and the
movies shown) and the selection steps that carry more than their line says (a pre-filled selection, a confirmation).
The questionnaires have none: their answers follow the blind rule of results/dashboard.py.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional

STEP_LABEL = "Recorded for this step"
LIST_LABEL = "Recorded for this list"
MISSING = "\u2013"
_CUE = re.compile(r" \u00b7 (?=e\.g\. |feature \d+$)")


def f3(v) -> str:
    """A number with three decimals; a whole number, a text or a truth value as it is; nothing as a dash."""
    if v is None or v == "":
        return MISSING
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "%.3f" % v
    return str(v)


def _label(v) -> str:
    """A stored label as the page writes it (the cue separator reads as a comma)."""
    return MISSING if v is None else _CUE.sub(", ", str(v))


def _direction(sign) -> str:
    try:
        s = float(sign)
    except (TypeError, ValueError):
        return f3(sign)
    return "more" if s > 0 else "less" if s < 0 else "none"


def _rows(value) -> List[dict]:
    return [r for r in value or [] if isinstance(r, dict)] if isinstance(value, list) else []


def _facts(payload: dict, pairs) -> List[list]:
    """[[name, value]] for the (name, key) pairs whose key is in the payload with a value."""
    out = []
    for name, key in pairs:
        v = payload.get(key)
        if v is None or v == "" or isinstance(v, (list, dict)):
            continue
        out.append([name, f3(v)])
    return out


def _table(title: str, columns: List[str], rows: List[list], note: Optional[str] = None) -> Optional[dict]:
    if not rows:
        return None
    out = {"title": title, "columns": columns, "rows": [[c if isinstance(c, str) else f3(c) for c in r] for r in rows]}
    if note:
        out["note"] = note
    return out


def _done(label: str, facts: List[list], tables: List[Optional[dict]]) -> Optional[dict]:
    tables = [t for t in tables if t]
    if not facts and not tables:
        return None
    return {"label": label, "facts": facts, "tables": tables}


# ---- tables shared by the approaches ----------------------------------------------------------------------------------


def code_table(title: str, code, note: Optional[str] = None) -> Optional[dict]:
    """The SAE features of a text or example request: unit, feature number, label, name, name status, coefficient."""
    rows = _rows(code)
    raw = any("coef_raw" in r for r in rows)
    cols = ["Unit", "SAE feature", "Label", "Plain name", "Name status", "Coefficient"] + (["Before scaling"] if raw else [])
    body = []
    for r in rows:
        line = [f3(r.get("atom_id", r.get("id"))), f3(r.get("feature")), _label(r.get("label")), f3(r.get("name")),
                f3(r.get("name_status")), f3(_float(r.get("coef")))]
        if raw:
            line.append(f3(_float(r.get("coef_raw"))))
        body.append(line)
    return _table(title, cols, body, note)


def bars_table(shown, title: str = "Bars shown to the participant") -> Optional[dict]:
    return _table(title, ["Label on the bar", "SAE feature", "Name status", "Coefficient", "Units behind the bar"],
                  [[_label(b.get("label")), f3(b.get("feature")), f3(b.get("name_status")), f3(_float(b.get("coef"))),
                    ", ".join(str(a) for a in b.get("atoms") or []) or MISSING] for b in _rows(shown)])


def clauses_table(title: str, clauses) -> Optional[dict]:
    """Text clauses as the request bookkeeping stores them (phrase, direction, how often the clause is in force)."""
    return _table(title, ["Clause", "Direction", "Count"],
                  [[f3(c.get("phrase") or c.get("query")), _direction(c.get("sign")), f3(c.get("count", 1))]
                   for c in _rows(clauses)])


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


# ---- one record per step type -----------------------------------------------------------------------------------------


def _feature_adjustment(p: dict) -> Optional[dict]:
    facts = _facts(p, (("approach", "modality"), ("steering method", "strategy"), ("sent by", "source"),
                       ("steering changed", "steering_changed")))
    if isinstance(p.get("liked_movie_ids"), list):
        facts.append(["selected movies sent along", str(len(p["liked_movie_ids"]))])
    moved = _table("Sliders moved in this request",
                   ["Control id", "SAE feature", "Shown label", "Plain name", "Name status", "Before", "After", "Coefficient"],
                   [[f3(f.get("control_id")), f3(f.get("feature")), _label(f.get("label")), f3(f.get("name")),
                     f3(f.get("name_status")), f3(_float(f.get("before"))), f3(_float(f.get("after"))),
                     f3(_float(f.get("coef")))] for f in _rows(p.get("features"))],
                   "Coefficient: the value sent for the slider in this request.")
    acting = _table("Features acting after this request",
                    ["SAE feature", "Shown label", "Plain name", "Name status", "Coefficient"],
                    [[f3(f.get("feature")), _label(f.get("label")), f3(f.get("name")), f3(f.get("name_status")),
                      f3(_float(f.get("coef")))] for f in _rows(p.get("acting_features"))],
                    "Coefficient: the value used for ranking the next list.")
    state = _table("Controls on the page when the request was sent",
                   ["Control id", "Shown label", "Before", "After", "Change", "Where it came from", "Found by searching"],
                   [[f3(c.get("id")), _label(c.get("label")), f3(_float(c.get("before"))), f3(_float(c.get("after"))),
                     f3(_float(c.get("delta"))), f3(c.get("source")), f3(c.get("search_query"))]
                    for c in _rows(p.get("control_state"))])
    sent = None
    if not _rows(p.get("features")) and isinstance(p.get("raw_cluster_adjustments"), dict):
        sent = _table("Changes sent", ["Control id", "Change"],
                      [[str(k), f3(_float(v))] for k, v in sorted(p["raw_cluster_adjustments"].items())])
    text = p.get("text_requests") if isinstance(p.get("text_requests"), dict) else {}
    return _done(STEP_LABEL, facts, [moved, acting, state, sent,
                                     clauses_table("Text clauses that acted in this request", text.get("acted")),
                                     clauses_table("Of them, typed since the last list", text.get("draft_committed"))])


def _text_request(p: dict) -> Optional[dict]:
    bridge = p.get("text_bridge") if isinstance(p.get("text_bridge"), dict) else {}
    requests = p.get("requests") if isinstance(p.get("requests"), dict) else {}
    facts = _facts(p, (("request text", "query"), ("sent by", "trigger"), ("re-applied by Get Recommendations", "implicit"),
                       ("found something", "changed"), ("how requests combine", "composition_mode"),
                       ("method", "text_evidence")))
    facts += _facts(bridge, (("bridge form", "form"), ("beta", "beta"), ("features per clause (k)", "k"),
                             ("non-negative only", "nonneg"), ("dictionary", "dictionary"), ("unit kind", "atom_kind"),
                             ("step length", "step_norm"), ("step length per clause", "step_norm_clause"),
                             ("step length acting", "acting_step_norm"), ("residual", "residual"),
                             ("time to compute (ms)", "latency_ms")))
    clauses = _rows(bridge.get("clauses"))
    tables = [_table("Clauses of this request", ["Clause", "Direction", "Residual", "Features"],
                     [[f3(c.get("query")), _direction(c.get("sign")), f3(_float(c.get("residual"))),
                       str(len(_rows(c.get("code"))))] for c in clauses]),
              clauses_table("Typed in this request", requests.get("draft")),
              clauses_table("Clauses in force after this request", requests.get("acting_after"))]
    coded = [c for c in clauses if _rows(c.get("code"))]
    for c in coded:
        tables.append(code_table("Features of the clause \u201c%s\u201d (%s)" % (c.get("query"), _direction(c.get("sign"))),
                                 c.get("code")))
    if len(coded) != 1:  # one clause: its features are the request's
        tables.append(code_table("Features of the whole request", bridge.get("code")))
    tables.append(bars_table(p.get("shown")))
    return _done(STEP_LABEL, facts, tables)


def _clause_removed(p: dict) -> Optional[dict]:
    requests = p.get("requests") if isinstance(p.get("requests"), dict) else {}
    return _done(STEP_LABEL, _facts(p, (("removed by", "trigger"),)), [
        clauses_table("Clauses removed", p.get("removed")),
        clauses_table("Clauses in force afterwards", requests.get("acting_after")),
        code_table("Features of the request afterwards", p.get("code")),
        bars_table(p.get("shown"), "Bars shown afterwards")])


def _example_mark(p: dict, title_of: Callable) -> Optional[dict]:
    facts = []
    if p.get("movie_id") is not None:
        facts += [["movie", title_of(p["movie_id"])], ["movie id", f3(p["movie_id"])]]
    if p.get("direction") is not None:
        facts.append(["mark", {1: "more like this", -1: "less like this", 0: "mark removed"}.get(p["direction"], f3(p["direction"]))])
    if p.get("previous") is not None:
        facts.append(["mark before", {1: "more like this", -1: "less like this", 0: "none"}.get(p["previous"], f3(p["previous"]))])
    facts += _facts(p, (("made by", "trigger"),))
    rank = p.get("rank")
    if isinstance(rank, (int, float)) and not isinstance(rank, bool):
        facts.append(["place in the list", str(int(rank)) if float(rank).is_integer() else f3(rank)])
    facts += _facts(p, (("list", "list_id"), ("marks waiting in this round", "marks_in_round"),
                        ("round of the edited mark", "round")))
    if p.get("pending_step_norm") is not None:
        facts.append(["step length waiting", f3(_float(p["pending_step_norm"]))])
    return _done(STEP_LABEL, facts, [bars_table(p.get("shown"), "Bars shown after the mark")])


def _example_request(p: dict, title_of: Callable) -> Optional[dict]:
    marks = [[title_of(m), f3(m), "more like this"] for m in p.get("more_movie_ids") or []]
    marks += [[title_of(m), f3(m), "less like this"] for m in p.get("less_movie_ids") or []]
    facts = _facts(p, (("kind of request", "kind"), ("what acts", "act"), ("what the step is built from", "step_basis"),
                       ("step built from SAE features", "step_built_from_features"),
                       ("requests in this part so far", "rounds"), ("length of the direction", "direction_norm"),
                       ("residual of the description", "residual"), ("step length of this request", "step_norm"),
                       ("step length per request (setting)", "step_norm_group"),
                       ("step length of the part so far", "total_step_norm"), ("features in the description (k)", "k"),
                       ("non-negative only", "nonneg"), ("unit kind", "atom_kind"), ("beta", "beta"), ("centre", "centre")))
    if isinstance(p.get("step"), list) and p["step"]:
        facts.append(["step vector", "%d numbers recorded (in the download)" % len(p["step"])])
    note = None
    if p.get("step_built_from_features") is False:
        note = "The request moved the recommender directly; these features describe the step and did not build it."
    return _done(STEP_LABEL, facts, [
        _table("Marked movies sent", ["Movie", "Movie id", "Mark"], marks),
        code_table("Features describing the request", p.get("code"), note),
        bars_table(p.get("shown"))])


def _sliders_shown(p: dict) -> Optional[dict]:
    facts = _facts(p, (("screen", "screen"), ("list", "list_number"), ("steering panel visible", "panel_visible"),
                       ("sliders offered", "n_controls"), ("of them in the grid", "n_grid"),
                       ("sliders per screen (setting)", "num_sliders"), ("how they were chosen", "selection_rule"),
                       ("catalogue", "catalogue"), ("catalogue file", "catalogue_file"),
                       ("features with a slider in the catalogue", "catalogue_controls"),
                       ("features with a name", "named_features"), ("SAE model", "sae_model_id"),
                       ("recommendation set", "recommendation_set_id")))
    rows = _rows(p.get("controls"))
    value = any("value" in c for c in rows)
    cols = ["Position", "Where", "Control id", "SAE feature", "Shown label", "Plain name", "Name status", "Why offered"]
    body = []
    for c in rows:
        feature = c.get("feature")
        if feature is None and isinstance(c.get("features"), list):
            feature = ", ".join(str(x) for x in c["features"])
        line = [f3(c.get("position")), f3(c.get("place")), f3(c.get("control_id")), f3(feature), _label(c.get("label")),
                f3(c.get("name")), f3(c.get("name_status")),
                f3(c.get("reason")) + ((" (%s)" % c["added_from"]) if c.get("added_from") else "")]
        if value:
            line.append(f3(_float(c.get("value"))))
        body.append(line)
    return _done(STEP_LABEL, facts, [_table("Sliders on screen", cols + (["Value"] if value else []), body)])


def _slider_change(p: dict) -> Optional[dict]:
    facts = _facts(p, (("control id", "feature_id"), ("shown label", "label"), ("before", "before"), ("after", "after"),
                       ("moved by", "trigger"), ("where on the page", "place"), ("found by searching", "found_via_query")))
    return _done(STEP_LABEL, [[k, _label(v) if k == "shown label" else v] for k, v in facts], [])


def _feature_search(p: dict) -> Optional[dict]:
    facts = _facts(p, (("search text", "query"), ("results", "result_count")))
    hits = _table("Concepts found", ["Control id", "SAE feature", "Label", "Name status", "Match"],
                  [[f3(h.get("id")), f3(h.get("feature")), _label(h.get("label")), f3(h.get("name_status")),
                    f3(_float(h.get("match_score")))] for h in _rows(p.get("hits"))])
    return _done(STEP_LABEL, facts, [hits])


def _list_shown(p: dict) -> Optional[dict]:
    facts = _facts(p, (("recommendation set", "recommendation_set_id"), ("list in the part", "list_number"),
                       ("list id", "list_id"), ("approach", "steering_mode"), ("movies", "movie_count"),
                       ("followed a round without a change", "no_steering"),
                       ("share replaced by this round's change", "replaced_share")))
    if isinstance(p.get("list_without_step"), list) and p["list_without_step"]:
        facts.append(["the list without this round's change", "%d movie ids recorded (in the download)" % len(p["list_without_step"])])
    items = _rows(p.get("items"))
    scored = [k for k in ("score", "cf_score", "genre_score", "steering_score") if any(it.get(k) is not None for it in items)]
    names = {"score": "Score", "cf_score": "Collaborative score", "genre_score": "Genre score", "steering_score": "Steering score"}
    movies = _table("Movies shown", ["Place", "Movie", "Movie id", "Genres"] + [names[k] for k in scored],
                    [[f3(it.get("rank")), f3(it.get("title")), f3(it.get("movie_id")), f3(it.get("genres"))]
                     + [f3(_float(it.get(k))) for k in scored] for it in items])
    return _done(LIST_LABEL, facts, [movies])


def _selection_prefilled(p: dict, title_of: Callable) -> Optional[dict]:
    facts = _facts(p, (("recommendation set", "recommendation_set_id"), ("list in the part", "list_number"),
                       ("selection rule", "selection_scope"), ("movies filled in", "n_prefilled")))
    if isinstance(p.get("source_approach_index"), int) and not isinstance(p.get("source_approach_index"), bool):
        facts.append(["filled in from part", str(p["source_approach_index"] + 1)])
    missing = p.get("not_on_list")
    if isinstance(missing, list):
        facts.append(["of them not on this list", str(len(missing))])
        absent = {str(m) for m in missing}
    else:
        if isinstance(missing, (int, float)) and not isinstance(missing, bool):
            facts.append(["of them not on this list", str(int(missing))])
        absent = None
    ids = [m for m in p.get("movie_ids") or [] if m is not None] if isinstance(p.get("movie_ids"), list) else []
    cols = ["Movie", "Movie id"] + (["On this list"] if absent is not None else [])
    body = [[title_of(m), f3(m)] + ([f3(str(m) not in absent)] if absent is not None else []) for m in ids]
    return _done(STEP_LABEL, facts, [_table("Movies filled in", cols, body)])


def _confirmation(p: dict, title_of: Callable) -> Optional[dict]:
    facts = _facts(p, (("list in the part", "list_number"), ("selection rule", "selection_scope"),
                       ("selected on this list", "n_selected"), ("final confirmation", "is_final_confirmation")))
    if isinstance(p.get("liked_movies"), list):
        facts.append(["selected in the part so far", str(len(p["liked_movies"]))])
    source = p.get("prefill_source_approach_index")
    if isinstance(source, int) and not isinstance(source, bool):
        facts.append(["filled in from part", str(source + 1)])
    tables = []
    for title, key in (("Movies filled in before the confirmation", "prefilled_movie_ids"),
                       ("Filled-in movies the participant removed", "prefill_removed"),
                       ("Movies the participant added", "prefill_added")):
        v = p.get(key)
        if isinstance(v, list):
            tables.append(_table(title, ["Movie", "Movie id"], [[title_of(m), f3(m)] for m in v if m is not None]))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            facts.append([title[0].lower() + title[1:], str(int(v))])
    return _done(STEP_LABEL, facts, tables)


def record(step: dict, title_of: Optional[Callable] = None) -> Optional[dict]:
    """The record of one step (see the module docstring), or None."""
    title_of = title_of or (lambda movie_id: "movie %s" % movie_id)
    t = step.get("type")
    p = step.get("payload") if isinstance(step.get("payload"), dict) else {}
    if t == "feature-adjustment":
        return _feature_adjustment(p)
    if t == "text-steering-parsed":
        return _text_request(p)
    if t == "text-clause-removed":
        return _clause_removed(p)
    if t == "example-mark":
        return _example_mark(p, title_of)
    if t == "example-steering-applied":
        return _example_request(p, title_of)
    if t == "sliders-shown":
        return _sliders_shown(p)
    if t == "feature-search":
        return _feature_search(p)
    if t == "ui-event" and p.get("action") == "slider-change":
        return _slider_change(p)
    if t == "slider-restored-from-history":
        return _done(STEP_LABEL, _facts(p, (("control id", "feature_id"), ("value", "value"))), [])
    if t == "global-reset":
        return _done(STEP_LABEL, _facts(p, (("what was reset", "scope"), ("reset by", "trigger"))), [])
    if t == "recommendations-shown":
        return _list_shown(p)
    if t == "selection-prefilled":
        return _selection_prefilled(p, title_of)
    if t == "preferences-approved":
        return _confirmation(p, title_of)
    return None
