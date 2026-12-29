"""A participant's session step by step, from the event log alone (2026-11-28).

Input: the participant's events as dicts with the columns of the export's ``events.csv`` / ``events.jsonl`` (``seq``,
``type``, ``source``, ``server_ts``, ``client_ts``, ``approach_id``, ``approach_index``, ``iteration``, ``payload``;
the payload a dict or its JSON text), or ``study_event`` rows (``events_of_participation``). Output: one step per
participant action or system answer, in the order it happened, with time, block, round, action, object and value
(``steps``), and plain lines (``lines``). The anonymised export withholds free text (the goals, the text requests,
the questionnaires' comments): those values read ``[withheld: free text]`` unless the reviewed free-text export is
used.

Order: server events in their sequence number (gap-free per participation). Browser events carry the browser's
clock and reach the server in batches, so their sequence number is their arrival; they are placed by their own time,
shifted by the browser clock's offset (``clock_offset``: bounded from both sides by the page's own requests and the
server events they wrote). Every line prints the stored sequence number, so the stored order stays visible.

Rounds: a block has the first list, a round of steering after each of the first lists (``num_iterations``) and the
final list. ``round`` is the list on screen when the action happened (1 .. rounds + 1; the last is the final list).
A list is named by its number in the block (``list_number``; counted for exports made before that field existed).

``scripts/reconstruct_journey.py`` prints it for an export; the results page's Journey view shows the same steps.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .unit_line import unit_line

WITHHELD = "[withheld: free text]"
# browser bookkeeping without a participant action of its own (shown with verbose=True)
QUIET = {"net.request", "net.response", "ui.click", "autosave", "client.queue-overflow", "completeness-checked"}


def _ts(value) -> Optional[datetime.datetime]:
    if value in (None, ""):
        return None
    if isinstance(value, datetime.datetime):
        return value.replace(tzinfo=None)
    try:
        return datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalise(event: dict) -> dict:
    """One event as {seq, type, source, server_ts, client_ts, approach_id, approach_index, iteration, payload}."""
    payload = event.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload) if payload else {}
        except ValueError:
            payload = {}
    return {
        "seq": _int(event.get("seq")),
        "type": str(event.get("type") or ""),
        "source": str(event.get("source") or "server"),
        "server_ts": _ts(event.get("server_ts")),
        "client_ts": _ts(event.get("client_ts")),
        "approach_id": event.get("approach_id") or None,
        "approach_index": _int(event.get("approach_index")),
        "iteration": _int(event.get("iteration")),
        "payload": payload if isinstance(payload, dict) else {},
    }


def events_of_participation(participation_id: int) -> List[dict]:
    """The participation's rows of the event log (the live database), normalised."""
    from server.platform.eventlog.models import StudyEvent

    rows = StudyEvent.query.filter(StudyEvent.participation_id == participation_id).order_by(StudyEvent.seq).all()
    return [normalise({c: getattr(r, c) for c in ("seq", "type", "source", "server_ts", "client_ts", "approach_id",
                                                   "approach_index", "iteration", "payload")}) for r in rows]


def load_export(path) -> Dict[str, List[dict]]:
    """{participant_code: events} from an export ZIP (events.jsonl, else events.csv) or an events.csv file."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if "events.jsonl" in names:
                rows = [json.loads(line) for line in z.read("events.jsonl").decode("utf-8").splitlines() if line.strip()]
            else:
                rows = list(csv.DictReader(io.StringIO(z.read("events.csv").decode("utf-8"))))
    else:
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
    out: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        out[str(r.get("participant_code"))].append(normalise(r))
    return dict(out)


# the server event each page request writes (to bound the browser clock's offset from both sides)
PATH_EVENT = {
    "/sae_steering/example-mark": "example-mark",
    "/sae_steering/adjust-features": "feature-adjustment",
    "/sae_steering/approve-preferences": "preferences-approved",
    "/sae_steering/log-movie-feedback": "movie-feedback",
    "/sae_steering/parse-text-steering": "text-steering-parsed",
    "/sae_steering/clear-text-steering": "global-reset",
    "/sae_steering/remove-text-clause": "text-clause-removed",
    "/sae_steering/reset": "global-reset",
    "/utils/selected-item": "elicitation-pick",
    "/utils/deselected-item": "elicitation-pick",
    "/sae_steering/log-feature-search": "feature-search",
}


def clock_offset(evs: List[dict]) -> datetime.timedelta:
    """Server clock minus browser clock for one participation.

    A request the page sent (net.request at browser time c1, its net.response at c2) wrote its server event at
    server time s, so the offset lies in [s - c2, s - c1]; the intersection over every such request bounds it from
    both sides and its middle is used. Without such pairs: the smallest server-minus-browser difference of the
    browser events (their clock offset plus the shortest delivery)."""
    client = [e for e in evs if e["source"] != "server" and e["client_ts"] and e["server_ts"]]
    if not client:
        return datetime.timedelta(0)
    rough = min(e["server_ts"] - e["client_ts"] for e in client)
    responses = {e["payload"].get("request_id"): e for e in client if e["type"] == "net.response"}
    by_type: Dict[str, List[dict]] = defaultdict(list)
    for e in evs:
        if e["source"] == "server" and e["server_ts"]:
            by_type[e["type"]].append(e)
    lo = hi = None
    slack = datetime.timedelta(seconds=2)
    for req in (e for e in client if e["type"] == "net.request"):
        typ = PATH_EVENT.get(req["payload"].get("path"))
        resp = responses.get(req["payload"].get("request_id"))
        if not typ or resp is None or resp["client_ts"] < req["client_ts"]:
            continue
        a, b = req["client_ts"] + rough - slack, resp["client_ts"] + rough + slack
        mid = req["client_ts"] + (resp["client_ts"] - req["client_ts"]) / 2 + rough
        cands = [s for s in by_type.get(typ, []) if a <= s["server_ts"] <= b]
        if not cands:
            continue
        s = min(cands, key=lambda x: abs(x["server_ts"] - mid))["server_ts"]
        lo = s - resp["client_ts"] if lo is None else max(lo, s - resp["client_ts"])
        hi = s - req["client_ts"] if hi is None else min(hi, s - req["client_ts"])
    if lo is not None and lo <= hi:
        return lo + (hi - lo) / 2
    return rough


def _ordered(events: Iterable[dict]) -> List[dict]:
    evs = [normalise(e) for e in events]  # idempotent
    offset = clock_offset(evs)
    for e in evs:
        if e["source"] != "server" and e["client_ts"]:
            e["time"] = e["client_ts"] + offset
        else:
            e["time"] = e["server_ts"]
    far = datetime.datetime.max
    return sorted(evs, key=lambda e: (e["time"] or far, 0 if e["source"] == "server" else 1, e["seq"] or 0))


def _ids(values, limit=None) -> str:
    vals = [str(v) for v in (values or [])]
    if limit and len(vals) > limit:
        return "[%s, ... %d in all]" % (", ".join(vals[:limit]), len(vals))
    return "[%s]" % ", ".join(vals)


def _num(v, digits=3) -> str:
    try:
        return ("%." + str(digits) + "f") % float(v)
    except (TypeError, ValueError):
        return str(v)


def trace_tag(row) -> str:
    """The feature trace of a logged row as one tag: ``[feature 123]``, with ``°`` for a name outside the study catalogue
    (limited naming evidence) and ``no name`` for an unnamed feature. Empty for a row without a trace (earlier catalogues)."""
    if not isinstance(row, dict) or row.get("feature") is None:
        return ""
    status = row.get("name_status")
    return " [feature %s%s]" % (row["feature"], " \u00b0" if status == "limited_evidence" else ", no name" if status == "unnamed" else "")


def _code(code, limit=8) -> str:
    """An SAE code: unit (atom) id, its label and weight."""
    parts = ["%s %s %s%s" % (c.get("atom_id", c.get("id")), repr(c.get("label")), _num(c.get("coef"), 4), trace_tag(c))
             for c in (code or [])[:limit]]
    more = " ... %d units in all" % len(code) if code and len(code) > limit else ""
    return "{%s%s}" % ("; ".join(parts), more)


def _bars(shown) -> str:
    return "{%s}" % "; ".join("%s %s (units %s)%s" % (repr(b.get("label")), _num(b.get("coef"), 3),
                                                       ",".join(str(a) for a in b.get("atoms") or []), trace_tag(b))
                              for b in shown or [])


def _count(v) -> Optional[int]:
    """How many: the length of a list, or a number as it is; None for anything else."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (list, tuple)):
        return len(v)
    if isinstance(v, (int, float)):
        return int(v)
    return None


def prefill_words(p: dict) -> str:
    """``kept 7 of the 9 filled in, added 1`` for a confirmation that followed a pre-filled selection (the payload's
    ``prefilled_movie_ids``, ``prefill_removed``, ``prefill_added``: lists of movie ids or counts); empty when the
    confirmation carries no pre-fill."""
    filled = _count(p.get("prefilled_movie_ids"))
    if not filled:
        return ""
    removed, added = _count(p.get("prefill_removed")) or 0, _count(p.get("prefill_added")) or 0
    return "kept %d of the %d filled in, added %d" % (max(0, filled - removed), filled, added)


def _answers(ans) -> str:
    return ", ".join("%s=%s" % (k, v) for k, v in sorted((ans or {}).items()))


def describe(e: dict, ctx: dict) -> Optional[tuple]:
    """(action, object, value) of one event, or None for an event without a step of its own."""
    t, p = e["type"], e["payload"]
    if t == "study-started":
        return "joined", "channel %s" % p.get("channel"), ""
    if t == "approach-order-assigned":
        return "order assigned", "approaches %s" % _ids(p.get("approach_order")), "labels %s" % _ids(p.get("approach_labels"))
    if t == "consent-given":
        return "gave consent", p.get("page") or "", ""
    if t == "elicitation-search":
        return "searched a movie", repr(p.get("query")), "%s results" % p.get("result_count")
    if t == "elicitation-pick":
        verb = "picked movie" if p.get("action") == "select" else "un-picked movie"
        return verb, str(p.get("movie_id")), "%s picked" % p.get("selected_count", "?")
    if t == "elicitation-completed":
        movies = p.get("selected_movies") or []
        return "finished movie picking", _ids([m.get("movie_id") for m in movies]), "%d movies" % len(movies)
    if t == "approach-started":
        return "block started", "%s (%s)" % (e.get("approach_id"), p.get("steering_mode")), p.get("approach_name") or ""
    if t == "goal-text":
        return "stated goal", repr(p.get("text")), ""
    if t == "study-goal":
        return "stated the goal of the whole study", repr(p.get("text")), ""
    if t == "recommendations-shown":
        n = p.get("list_number") or ctx["lists"].get(e["approach_index"], 0)
        final = n == ctx["rounds"] + 1
        obj = "final list" if final else "list %d" % n
        notes = []
        if p.get("no_steering") is True:
            notes.append("after a round without change")
        if p.get("replaced_share") is not None:
            notes.append("replaced share %s vs. the list without this round's change %s"
                         % (_num(p.get("replaced_share"), 2), _ids(p.get("list_without_step"), 5)))
        notes.append(unit_line(p))
        items = [it.get("movie_id") for it in p.get("items") or []]
        return "list shown", obj, _ids(items) + ("; " + "; ".join(notes) if notes else "")
    if t == "sliders-shown":
        # the exposure record: the sliders on screen with a list, moved or not
        rows = [c for c in p.get("controls") or [] if isinstance(c, dict)]
        if p.get("panel_visible") is False:
            return "sliders offered", "none", "the final list hides the steering panel"

        def ref(c):
            return ("feature %s" % c["feature"]) if c.get("feature") is not None else str(c.get("control_id"))

        grid = [ref(c) for c in rows if c.get("place") == "grid"]
        kept = [ref(c) for c in rows if c.get("place") != "grid"]
        value = "grid %s" % _ids(grid)
        if kept:
            value += "; kept in Previous adjustments %s" % _ids(kept)
        return "sliders offered", "%d (%s)" % (len(rows), p.get("screen")), value
    if t == "selection-prefilled":
        # the selection of an earlier block was filled in for this list (2026-12-17); the participant may change it
        src = p.get("source_approach_index")
        n = _count(p.get("n_prefilled"))
        n = n if n is not None else len(p.get("movie_ids") or [])
        missing = _count(p.get("not_on_list"))
        return "selection filled in", "from block %s" % (src + 1 if isinstance(src, int) and not isinstance(src, bool) else "?"), \
            "%d movies %s%s" % (n, _ids(p.get("movie_ids")), ("; %d not on this list" % missing) if missing else "")
    if t == "movie-feedback":
        verb = "selected movie" if p.get("action") == "like" else "unselected movie"
        rank = p.get("rank")
        where = "place %s in the list" % (int(rank) if isinstance(rank, (int, float)) else rank)
        return verb, str(p.get("movie_id")), where + ("; filled in, not a click" if p.get("prefilled") is True else "")
    if t == "preferences-approved":
        what = "confirmed final selection" if p.get("is_final_confirmation") else "confirmed selection"
        kept = prefill_words(p)
        return what, _ids(p.get("liked_movies")), "%d selected in the block%s" % (
            len(p.get("liked_movies") or []), ("; " + kept) if kept else "")
    if t == "ui-event":
        act = p.get("action")
        if act == "slider-change":
            label = (" %r" % p.get("label")) if p.get("label") else ""
            how = (" (%s)" % p.get("trigger")) if p.get("trigger") else ""
            return "moved slider" + how, "%s%s" % (p.get("feature_id"), label), "%s -> %s" % (
                _num(p.get("before"), 2), _num(p.get("after"), 2))
        if act == "undo":
            return "undo (%s)" % p.get("source"), str(p.get("feature_id") if p.get("feature_id") is not None else ""), \
                "%s -> %s" % (p.get("before"), p.get("after"))
        if act == "remove-request":
            return "removed the text request (x)", "", ""
        if act == "suggestion-click":
            return "clicked a suggestion", str(p.get("cluster_id")), repr(p.get("text"))
        if act == "no-change-asked":
            return "pressed Update without a change (asked first)", str(p.get("source") or ""), str(p.get("trigger") or "")
        return "page event %s" % act, str(p.get("source") or ""), ""
    if t == "slider-restored-from-history":
        return "restored slider from history", str(p.get("feature_id")), _num(p.get("value"), 2)
    if t == "feature-search":
        hits = ["%s%s" % (h.get("id"), trace_tag(h)) for h in p.get("hits") or []]
        return "searched concepts", repr(p.get("query")), "%s found %s" % (p.get("result_count"), _ids(hits, 5))
    if t == "feature-adjustment":
        sent = {k: v for k, v in (p.get("raw_cluster_adjustments") or {}).items() if abs(float(v or 0)) > 1e-9}
        state = [s for s in p.get("control_state") or [] if abs(float(s.get("delta") or 0)) > 1e-9]
        parts = []
        if sent:
            parts.append("slider changes sent %s" % ", ".join("%s %+.2f" % kv for kv in sorted(sent.items())))
        if state:
            parts.append("controls %s" % "; ".join("%s %r %s -> %s%s" % (
                s.get("id"), s.get("label"), _num(s.get("before"), 2), _num(s.get("after"), 2),
                " (found by search)" if s.get("source") == "search" else "") for s in state))
        if p.get("features"):
            parts.append("SAE features moved %s" % "; ".join(
                "%s%s %+.2f" % (repr(f.get("label")), trace_tag(f), float(f.get("coef") or 0)) for f in p["features"]))
        acted = p.get("text_requests") if isinstance(p.get("text_requests"), dict) else {}
        if acted.get("acted_text"):
            parts.append("text clauses acting: %s" % acted["acted_text"])
        changed = p.get("steering_changed")
        parts.append("nothing changed" if changed is False else "steering changed" if changed else "")
        return "Get Recommendations", "", "; ".join(x for x in parts if x)
    if t == "text-steering-parsed":
        tb = p.get("text_bridge") if isinstance(p.get("text_bridge"), dict) else {}
        how = p.get("trigger") or ("get-recommendations" if p.get("implicit") else "button")
        if p.get("changed") is False:
            return "text request found nothing (%s)" % how, repr(p.get("query")), "the request in force stays"
        clauses = "; ".join("%s %s" % ("+" if (c.get("sign") or 0) > 0 else "-", repr(c.get("query")))
                            for c in tb.get("clauses") or [])
        value = []
        if clauses:
            value.append("clauses %s" % clauses)
        if tb.get("code"):
            value.append("SAE code %s" % _code(tb.get("code")))
        if tb.get("step_norm") is not None:
            value.append("step norm %s" % _num(tb.get("step_norm"), 4))
        if p.get("shown"):
            value.append("bars %s" % _bars(p.get("shown")))
        if not value and p.get("features"):
            value.append("concepts %s" % ", ".join("%s %s" % (f.get("label"), _num(f.get("weight"), 2))
                                                  for f in p.get("features")))
        return "text request applied (%s)" % how, repr(p.get("query")), "; ".join(value)
    if t == "text-clause-removed":
        gone = "; ".join("%s %r x%s" % ("+" if (c.get("sign") or 0) > 0 else "-", c.get("query"), c.get("count", 1))
                         for c in p.get("removed") or [])
        return "text clause removed", gone, "acts with the next list; then: %s%s" % (
            (p.get("requests") or {}).get("acting_text") or "no clause",
            ("; bars %s" % _bars(p.get("shown"))) if p.get("shown") else "")
    if t == "global-reset":
        if p.get("scope") == "text-request":
            return "text request removed (%s)" % p.get("trigger"), "", ""
        return "reset all controls", str(p.get("scope")), str(p.get("trigger") or "")
    if t == "example-mark":
        d = {1: "more like this", -1: "less like this", 0: "mark removed"}.get(p.get("direction"), p.get("direction"))
        rank = p.get("rank")
        where = ("place %d" % int(rank)) if isinstance(rank, (int, float)) else "undo"
        return "marked movie: %s" % d, str(p.get("movie_id")), "%s; was %s; %s marks now" % (
            where, p.get("previous"), p.get("marks_in_round"))
    if t == "example-steering-applied":
        if "more_movie_ids" not in p and "less_movie_ids" not in p:
            return "example steering", _ids(p.get("movie_ids")), ""
        value = ["more %s, less %s" % (_ids(p.get("more_movie_ids")), _ids(p.get("less_movie_ids")))]
        if p.get("code"):
            value.append("SAE code %s" % _code(p.get("code")))
        value.append("step norm %s, block step norm %s" % (_num(p.get("step_norm"), 4), _num(p.get("total_step_norm"), 4)))
        if p.get("shown"):
            value.append("bars %s" % _bars(p.get("shown")))
        return "marks sent with Get Recommendations", p.get("kind") or "", "; ".join(value)
    if t == "block-finished-early":
        waiting = ("%s change(s) waiting were dropped" % p.get("pending_count") if p.get("pending_count")
                   else "changes waiting were dropped" if p.get("pending_changes") else "nothing was waiting")
        return "finished the block early with the list on screen", "round %s of %s" % (p.get("round"), p.get("max_rounds")), \
            "%s list request(s) sent; %s" % (p.get("rounds_used"), waiting)
    if t == "approach-complete":
        how = ("finished early after %s list request(s)" % p.get("rounds_used")) if p.get("finished_early") else (
            "%s list request(s)" % p.get("rounds_used") if p.get("rounds_used") is not None else "")
        return "block finished", e.get("approach_id") or "", how
    if t == "approach-questionnaire":
        att = p.get("attention_check_passed")
        return "block questionnaire", "attention check %s" % ("passed" if att else "failed" if att is False else "-"), \
            _answers(p.get("answers"))
    if t == "final-questionnaire":
        ranks = p.get("rank_conditions")
        value = ("ranks %s; " % json.dumps(ranks, sort_keys=True)) if ranks else ""
        return "final page", "", value + _answers(p.get("answers"))
    if t == "study-complete":
        return "study finished", "", ""
    if t == "completeness-checked":
        return "completeness check", "complete" if p.get("complete") else "INCOMPLETE", "; ".join(p.get("missing") or [])
    if t == "page.lifecycle":
        word = {"load": "page opened", "hidden": "left the page (hidden)", "visible": "returned to the page",
                "pagehide": "page closed", "online": "back online", "offline": "went offline"}.get(p.get("state"), p.get("state"))
        return word, p.get("path") or "", ""
    if t == "page.viewport":
        return "window size (%s)" % p.get("reason"), p.get("path") or "", "%sx%s (screen %sx%s)" % (
            p.get("width"), p.get("height"), p.get("screen_width"), p.get("screen_height"))
    if t == "ui.click":
        return "clicked %s" % p.get("control"), str(p.get("element_id") or ""), str(p.get("label") or p.get("value") or "")
    if t == "net.request":
        return "request", "%s %s" % (p.get("method"), p.get("path")), ""
    if t == "net.response":
        return "response", str(p.get("status")), "%s ms" % p.get("duration_ms")
    if t == "autosave":
        return "autosave", str(p.get("trigger")), ""
    if t == "client.error":
        return "page error", str(p.get("message")), ""
    return t, "", ""


def steps(events: Iterable[dict], *, rounds: int = 3, verbose: bool = False) -> List[dict]:
    """The steps of one participant (see the module docstring)."""
    out: List[dict] = []
    ctx = {"rounds": int(rounds), "lists": defaultdict(int)}
    started = set()
    for e in _ordered(events):
        t = e["type"]
        if t == "approach-started" and e["approach_index"] is not None:
            started.add(e["approach_index"])
        if t == "recommendations-shown":
            ctx["lists"][e["approach_index"]] += 1
        if t in QUIET and not verbose:
            continue
        d = describe(e, ctx)
        if d is None:
            continue
        action, obj, value = d
        in_block = e["approach_index"] is not None and e["approach_index"] in started
        if t in ("recommendations-shown", "sliders-shown"):  # named by the list on screen
            rnd = e["payload"].get("list_number") or ctx["lists"][e["approach_index"]]
        else:
            rnd = e["iteration"] if in_block else None
        out.append({
            "seq": e["seq"], "time": e["time"], "source": e["source"], "type": t,
            "block": (e["approach_index"] + 1) if in_block else None, "approach_id": e["approach_id"] if in_block else None,
            "round": rnd, "final": bool(in_block and rnd == ctx["rounds"] + 1),
            "action": action, "object": obj, "value": value,
            "payload": e["payload"],  # the event's own data (the results page's participant view words it)
        })
    return out


def where(step: dict) -> str:
    if step["block"] is None:
        return "-"
    return "%d:%s" % (step["block"], step["approach_id"] or "?")


def round_name(step: dict) -> str:
    if step["round"] is None:
        return "-"
    return "final" if step["final"] else "R%d" % step["round"]


def lines(step_list: List[dict], *, width: Optional[int] = None) -> List[str]:
    """``HH:MM:SS.mmm  seq  block  round  action  object  value`` per step."""
    out = []
    for s in step_list:
        tm = s["time"].strftime("%H:%M:%S.%f")[:-3] if s["time"] else "--:--:--.---"
        line = "%s  #%-4s %-5s %-5s %s | %s | %s" % (tm, s["seq"], where(s), round_name(s), s["action"], s["object"],
                                                      s["value"])
        out.append(line if not width or len(line) <= width else line[: width - 3] + "...")
    return out
