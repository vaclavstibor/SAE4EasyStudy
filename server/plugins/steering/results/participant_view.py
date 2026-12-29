"""One participant's page on the researcher side (rebuild of 2026-11-28 to ui_mockups/journey_1440x900.png).

Every step the participant took, in the order it happened, from the event log: the steps are those of
``results/steps.py`` (the same steps ``scripts/reconstruct_journey.py`` prints from an export), each put in plain
words here with a detail line under it, and grouped by part (the approaches in the participant's order). The facts
box beside them: entry channel, start, duration, order, the letters the participant saw, attention checks, the log's
completeness, the window size.

The researcher who may open the study sees the texts the participant typed (goals, text requests, searches): this
page reads the live database, not the anonymised export. What the participant ANSWERED in the questionnaires is
shown only once the study is closed (results/dashboard.py); before, a questionnaire step says how many questions
were answered and whether the attention check passed.

Since 2026-12-17 the page shows the steps as an outline (``tree``, results/step_tree.py: Start, each part with its
rounds, the questionnaire, the final page; every group collapsible, with a summary line) and every steering step and
every list carries a collapsed record of what the log holds for it (``record``, results/step_records.py: feature
numbers, name status, coefficients, the movies of a list). ``steps`` stays the flat list in the order it happened; the
outline holds exactly these items, in this order.
"""

from __future__ import annotations

import datetime
import re
from typing import Dict, List, Optional

from server.platform.eventlog.models import StudyCompleteness, StudyEvent
from server.platform.persistence.base_models import Participation
from server.plugins.steering.persistence.models import SaeQuestionnaireResponse, SaeStudyRun

from ..service.assignment import DEFAULT_DROPOUT_TIMEOUT
from ..service.channel import channel_of, extra_of
from ..service.study_monitor import code_of, condition_names, flag_of, where_now
from . import step_records, step_tree, steps
from .unit_line import unit_line

#: how many titles a long list of movies shows before "and N more" (the rest open on a click)
FIRST_MOVIES = 3
CRITERIA_WORDS = {"r1_preference": "overall", "r2_better_recs": "recommendations", "r3_more_control": "control",
                  "r4_easier": "ease"}
PLACE = {1: "1st", 2: "2nd", 3: "3rd"}


def _num(v, digits=2) -> str:
    try:
        return ("%+." + str(digits) + "f") % float(v)
    except (TypeError, ValueError):
        return str(v)


def _plain_num(v, digits=2) -> str:
    try:
        return ("%." + str(digits) + "f") % float(v)
    except (TypeError, ValueError):
        return str(v)


def _q(text) -> str:
    return "“%s”" % ("" if text is None else str(text))


def status_of(participation, now: datetime.datetime) -> dict:
    """The participant's status in the dashboard's words (the monitor's rules)."""
    flag = flag_of(participation)
    if flag:
        return {"key": flag, "text": "Left out: %s" % ("test" if flag == "test" else "withdrawn"), "cls": "status-inactive"}
    if participation.time_finished is not None:
        return {"key": "completed", "text": "Finished", "cls": ""}
    if participation.time_joined is not None and now - participation.time_joined > DEFAULT_DROPOUT_TIMEOUT:
        return {"key": "abandoned", "text": "Left without finishing", "cls": "status-inactive"}
    return {"key": "in_progress", "text": "In the study", "cls": "status-live"}


class _Words:
    """Plain words for each step type (the participant's actions and the system's answers)."""

    def __init__(self, conf: dict, order: List[int], labels: List[str], channel: str, titles: Dict[int, str],
                 answers_shown: bool, prolific_code: Optional[str]):
        self.conf, self.order, self.labels, self.channel = conf, order, labels, channel
        self.titles, self.answers_shown, self.prolific_code = titles, answers_shown, prolific_code
        self.models = list(conf.get("models") or [])
        self.names = condition_names(self.models)
        self.rounds = int(conf.get("num_iterations") or 3)
        self.n_parts = len(order) or len(self.models) or 1

    def title(self, movie_id) -> str:
        try:
            key = int(movie_id)
        except (TypeError, ValueError):
            return str(movie_id)
        return self.titles.get(key) or "movie %s" % key

    def part_name(self, block_index: int) -> tuple:
        idx = self.order[block_index] if block_index < len(self.order) else block_index
        name = self.names[idx] if 0 <= idx < len(self.names) else "?"
        letter = self.labels[idx] if 0 <= idx < len(self.labels) else None
        return name, letter

    def movies(self, ids) -> Optional[dict]:
        ids = [m for m in (ids or []) if m is not None]
        if not ids:
            return None
        titles = [self.title(m) for m in ids]
        return {"count": len(ids), "first": titles[:FIRST_MOVIES], "rest": titles[FIRST_MOVIES:], "ids": ids}

    def answers_line(self, answers: dict) -> str:
        return "; ".join("%s %s" % (k, v) for k, v in sorted((answers or {}).items()))

    def __call__(self, s: dict, start: Optional[datetime.datetime]) -> Optional[dict]:
        t, p = s["type"], s.get("payload") or {}
        text, detail, movies = None, None, None
        if t == "study-started":
            text = "Opened the link from Prolific" if self.channel == "prolific" else "Opened the study link (direct entry)"
        elif t == "approach-order-assigned":
            order = [int(i) for i in p.get("approach_order") or [] if str(i).isdigit()]
            text = "Order of the approaches assigned: %s" % " → ".join(
                self.names[i] if i < len(self.names) else str(i) for i in order)
            pairs = sorted((self.labels[i], self.names[i]) for i in range(min(len(self.labels), len(self.names)))
                           if self.labels[i])
            detail = "; ".join("%s = %s" % pair for pair in pairs) or None
        elif t == "consent-given":
            text = "Gave consent"
        elif t == "elicitation-search":
            text, detail = "Searched for a movie: %s" % _q(p.get("query")), "%s results" % p.get("result_count")
        elif t == "elicitation-pick":
            verb = "Picked" if p.get("action") == "select" else "Un-picked"
            text = "%s %s" % (verb, self.title(p.get("movie_id")))
            detail = "%s picked" % p.get("selected_count", "?")
        elif t == "elicitation-completed":
            chosen = [m.get("movie_id") for m in p.get("selected_movies") or [] if isinstance(m, dict)]
            text, movies = "Picked %d movies they like" % len(chosen), self.movies(chosen)
        elif t == "goal-text":
            text, detail = "Goal", _q(p.get("text"))
        elif t == "study-goal":
            text, detail = "Goal for the whole study", _q(p.get("text"))
        elif t == "recommendations-shown":
            n = s.get("round") or 0
            final = s.get("final")
            text = ("Final list shown (list %d of %d)" % (n, self.rounds + 1)) if final else (
                "Round %d: list %d of %d shown" % (n, n, self.rounds + 1))
            notes = []
            if p.get("no_steering") is True:
                notes.append("nothing was changed in the round before: the list followed the same settings")
            if p.get("replaced_share") is not None:
                notes.append("replaced share %s against the list without this round's change"
                             % _plain_num(p.get("replaced_share")))
            notes.append(unit_line(p))
            detail = "; ".join(notes) or None
            movies = self.movies([it.get("movie_id") for it in p.get("items") or [] if isinstance(it, dict)])
        elif t == "sliders-shown":
            rows = [c for c in p.get("controls") or [] if isinstance(c, dict)]
            grid = [c for c in rows if c.get("place") == "grid"]
            kept = [c for c in rows if c.get("place") != "grid"]
            if p.get("panel_visible") is False:
                text, detail = "No slider on screen", "the final list hides the steering panel"
            else:
                text = "%d slider%s offered" % (len(rows), "" if len(rows) == 1 else "s")
                parts = ["; ".join(_named(c) for c in grid)] if grid else []
                if kept:
                    parts.append("kept in Previous adjustments: " + "; ".join(_named(c) for c in kept))
                detail = "; ".join(parts) or None
        elif t == "selection-prefilled":
            # the selection of an earlier part, filled in for this list; the participant may change it before confirming
            src = p.get("source_approach_index")
            ids = p.get("movie_ids") if isinstance(p.get("movie_ids"), list) else []
            n = steps._count(p.get("n_prefilled"))
            n = len(ids) if n is None else n
            text = "Selection filled in from part %s: %d movie%s" % (
                src + 1 if isinstance(src, int) and not isinstance(src, bool) else "?", n, "" if n == 1 else "s")
            movies = self.movies(ids)
            missing = steps._count(p.get("not_on_list"))
            detail = ("%d of them not on this list" % missing) if missing else None
        elif t == "movie-feedback":
            rank = p.get("rank")
            where = " (place %d)" % int(rank) if isinstance(rank, (int, float)) else ""
            verb = "Selected" if p.get("action") == "like" else "Unselected"
            if p.get("prefilled") is True:  # written by the pre-fill, not a click
                verb, detail = "Filled in", "written by the pre-fill, not a click"
            text = "%s %s%s" % (verb, self.title(p.get("movie_id")), where)
        elif t == "preferences-approved":
            liked = p.get("liked_movies") or []
            what = "Confirmed the final selection" if p.get("is_final_confirmation") else "Confirmed the selection"
            text = "%s: %d selected in this part" % (what, len(liked))
            kept = steps.prefill_words(p)
            if kept:
                text += "; " + kept
            movies = self.movies(liked)
        elif t == "ui-event":
            act = p.get("action")
            if act == "slider-change":
                label = _shown(p.get("label") or "concept %s" % p.get("feature_id"))
                text = "Moved the slider %s from %s to %s" % (_q(label), _plain_num(p.get("before")),
                                                             _plain_num(p.get("after")))
                detail = ("by %s" % p.get("trigger")) if p.get("trigger") else None
            elif act == "undo":
                text, detail = "Undid a change", str(p.get("source") or "") or None
            elif act == "remove-request":
                text = "Removed the text request (×)"
            elif act == "suggestion-click":
                text = "Clicked the suggestion %s" % _q(p.get("text"))
            elif act == "no-change-asked":
                # the press that the page held back (2026-12-29); the update that may follow is its own step
                text = "Pressed Update without a change: the page asked first"
                detail = {"untouched": "nothing was moved, written or marked in the round",
                          "taken-back": "a change was taken back, or a text request found nothing"}.get(p.get("trigger"))
            else:
                text = "Page event: %s" % act
        elif t == "slider-restored-from-history":
            text = "Restored a slider from the history"
            detail = "concept %s at %s" % (p.get("feature_id"), _plain_num(p.get("value")))
        elif t == "feature-search":
            labels = [_named(h) if h.get("label") else h.get("id") for h in p.get("hits") or [] if isinstance(h, dict)]
            text = "Searched the concepts for %s" % _q(p.get("query"))
            detail = "%s found%s" % (p.get("result_count"), (": " + "; ".join(str(x) for x in labels[:5])) if labels else "")
        elif t == "feature-adjustment":
            text = "Get Recommendations"
            labels = {str(d.get("cluster_id")): d.get("label") for d in p.get("cluster_details") or [] if isinstance(d, dict)}
            state = [x for x in p.get("control_state") or [] if isinstance(x, dict) and _nonzero(x.get("delta"))]
            traced = {str(f.get("control_id")): f for f in p.get("features") or [] if isinstance(f, dict)}
            if state:
                parts = ["%s %s%s" % (_named({**x, **{k: v for k, v in (traced.get(str(x.get("id"))) or {}).items()
                                                      if k in ("feature", "name_status")}}) if x.get("label") else x.get("id"),
                                      _num(x.get("after")),
                                      " (found by search)" if x.get("source") == "search" else "") for x in state]
            else:
                parts = ["%s %s" % (_shown(labels.get(str(k)) or k), _num(v))
                         for k, v in sorted((p.get("raw_cluster_adjustments") or {}).items()) if _nonzero(v)]
            acted = (p.get("text_requests") or {}).get("acted_text") if isinstance(p.get("text_requests"), dict) else None
            if acted:
                parts.append("text clauses acting: %s" % acted)
            if p.get("steering_changed") is False:
                parts.append("nothing changed: the next list followed the same settings")
            detail = "; ".join(parts) or None
        elif t == "text-steering-parsed":
            if p.get("changed") is False:
                text, detail = "Text request found nothing: %s" % _q(p.get("query")), "the request in force stays"
            else:
                text = "Applied the text request %s" % _q(p.get("query"))
                bars = [b for b in p.get("shown") or [] if isinstance(b, dict)]
                tb = p.get("text_bridge") if isinstance(p.get("text_bridge"), dict) else {}
                if bars:
                    detail = "; ".join("%s %s" % (_named(b), _num(b.get("coef"))) for b in bars)
                elif tb.get("code"):
                    detail = "; ".join("%s %s" % (_named(c), _num(c.get("coef"))) for c in tb["code"][:6])
        elif t == "text-clause-removed":
            text = "Removed a text clause"
            detail = "acts with the next list: %s" % ((p.get("requests") or {}).get("acting_text") or "no clause left")
        elif t == "global-reset":
            text = "Removed the text request" if p.get("scope") == "text-request" else "Reset all controls"
        elif t == "example-mark":
            d = p.get("direction")
            title = self.title(p.get("movie_id"))
            text = {1: "Marked %s: more like this" % title, -1: "Marked %s: less like this" % title}.get(
                d, "Removed the mark on %s" % title)
            rank = p.get("rank")
            detail = "%s%s marks in this round" % (("place %d; " % int(rank)) if isinstance(rank, (int, float)) else "",
                                                   p.get("marks_in_round"))
        elif t == "example-steering-applied":
            more, less = p.get("more_movie_ids") or [], p.get("less_movie_ids") or []
            if "more_movie_ids" not in p and "less_movie_ids" not in p:
                text = "Example steering"
            elif not more and not less:
                text = "Sent no mark with Get Recommendations"
            else:
                text = "Sent %d mark%s with Get Recommendations" % (len(more) + len(less), "" if len(more) + len(less) == 1 else "s")
                bits = []
                if more:
                    bits.append("more like: " + ", ".join(self.title(m) for m in more))
                if less:
                    bits.append("less like: " + ", ".join(self.title(m) for m in less))
                bars = [b for b in p.get("shown") or [] if isinstance(b, dict)]
                if bars:
                    bits.append("; ".join("%s %s" % (_named(b), _num(b.get("coef"))) for b in bars))
                detail = "; ".join(bits)
        elif t == "block-finished-early":
            text = "Finished the part early with the list on screen (round %s of %s)" % (p.get("round"), p.get("max_rounds"))
            detail = "%s list request(s) sent; %s" % (p.get("rounds_used"), (
                "changes that were waiting were dropped" if p.get("pending_changes") else "nothing was waiting"))
        elif t == "approach-complete":
            text = "Finished the part" + (" (finished early)" if p.get("finished_early") else "")
        elif t == "approach-questionnaire":
            n = p.get("answer_count", len(p.get("answers") or {}))
            att = p.get("attention_check_passed")
            check = "; attention check %s" % ("passed" if att else "failed") if att is not None else ""
            text = "Questionnaire: %s answered%s" % (n, check)
            detail = self.answers_line(p.get("answers")) if self.answers_shown else "answers are shown here when the study is closed"
        elif t == "final-questionnaire":
            n = p.get("answer_count", len(p.get("answers") or {}))
            ranks = p.get("rank_conditions") if isinstance(p.get("rank_conditions"), dict) else {}
            text = "Final questions: %s answered%s" % (n, "; %d rankings given" % len(ranks) if ranks else "")
            if self.answers_shown:
                bits = []
                ids = {str(m.get("id")): self.names[i] for i, m in enumerate(self.models)}
                for crit, per in sorted(ranks.items()):
                    places = sorted((r, ids.get(a, a)) for a, r in (per or {}).items() if isinstance(r, int))
                    bits.append("%s: %s" % (CRITERIA_WORDS.get(crit, crit), ", ".join(
                        "%s %s" % (name, PLACE.get(r, r)) for r, name in places)))
                other = {k: v for k, v in (p.get("answers") or {}).items()
                         if not any(k.startswith(c + "_") for c in ranks)}
                if other:
                    bits.append(self.answers_line(other))
                detail = "; ".join(bits) or None
            else:
                detail = "answers are shown here when the study is closed"
        elif t == "study-complete":
            minutes = None
            if start and s.get("time"):
                minutes = int(round((s["time"] - start).total_seconds() / 60.0))
            text = "Finished the study" + (" after %d minutes" % minutes if minutes is not None else "")
            if self.channel == "prolific":
                detail = ("sent back to Prolific with the completion code" if self.prolific_code
                          else "the study has no Prolific completion code")
            else:
                detail = "shown their participant code"
        elif t == "completeness-checked":
            text = "Log checked: %s" % ("complete" if p.get("complete") else "data missing")
            detail = "; ".join(p.get("missing") or []) or None
        elif t == "page.lifecycle":
            text = "%s %s" % ({"load": "Opened the page", "hidden": "Left the page (hidden)", "visible": "Came back to the page",
                               "pagehide": "Closed the page", "online": "Back online", "offline": "Went offline"}.get(
                p.get("state"), str(p.get("state"))), p.get("path") or "")
        elif t == "page.viewport":
            text = "Window %s × %s" % (p.get("width"), p.get("height"))
            detail = "screen %s × %s (%s)" % (p.get("screen_width"), p.get("screen_height"), p.get("reason"))
        elif t == "client.error":
            text, detail = "Error on the page", str(p.get("message"))
        else:
            text = s.get("action") or t
            detail = "; ".join(x for x in (s.get("object"), s.get("value")) if x) or None
        if text is None:
            return None
        return {"text": text, "detail": detail, "movies": movies}


_CUE = re.compile(r" \u00b7 (?=e\.g\. |feature \d+$)")


def _shown(label) -> str:
    """A stored control label as the page writes it: the cue separator ("Name \u00b7 e.g. Movie") reads as a comma."""
    return _CUE.sub(", ", str(label))


def _named(row) -> str:
    """A row's name with its trace for the researcher: ``Name ° (feature 123)``; the ° marks a name outside the study
    catalogue (limited naming evidence), an unnamed feature already says so in its label."""
    if not isinstance(row, dict):
        return str(row)
    label = _shown(row.get("label") if row.get("label") is not None else row.get("id"))
    status = row.get("name_status")
    if row.get("feature") is None:
        return label
    mark = " \u00b0" if status == "limited_evidence" else ""
    return "%s%s%s" % (label, mark, "" if status == "unnamed" else " (feature %s)" % row["feature"])


def _nonzero(v) -> bool:
    try:
        return abs(float(v)) > 1e-9
    except (TypeError, ValueError):
        return False


def _iso(ts) -> Optional[str]:
    return ts.isoformat(timespec="seconds") + "Z" if ts else None


def display_items(step_list: List[dict], words: "_Words", start: Optional[datetime.datetime]) -> tuple:
    """``(items, raw)``: one display item per step (a part's header for its ``approach-started``, a worded step with its
    record of what the log holds otherwise) and, beside each, the raw step it was made from (the outline reads it)."""
    items: List[dict] = []
    raw: List[Optional[dict]] = []
    seen_parts = set()
    for s in step_list:
        if s["type"] == "approach-started" and s["block"] is not None:
            block = s["block"] - 1
            if block in seen_parts:
                continue
            seen_parts.add(block)
            name, letter = words.part_name(block)
            items.append({"kind": "part", "time": _iso(s["time"]), "text": "Part %d of %d: %s%s" % (
                block + 1, words.n_parts, ("Approach %s = " % letter) if letter else "", name),
                "detail": None, "movies": None, "seq": s["seq"]})
            raw.append(s)
            continue
        w = words(s, start)
        if w is None:
            continue
        item = {"kind": "step", "time": _iso(s["time"]), "seq": s["seq"], **w}
        record = step_records.record(s, words.title)
        if record:
            item["record"] = record
        items.append(item)
        raw.append(s)
    return items, raw


def build(participation: Participation, study, conf: dict, answers_shown: bool, now: Optional[datetime.datetime] = None) -> dict:
    """Everything the participant page shows (see the module docstring)."""
    now = now or datetime.datetime.utcnow()
    extra = extra_of(participation)
    order = [int(i) for i in extra.get("approach_order") or [] if str(i).isdigit()]
    labels = list(extra.get("approach_labels") or [])
    channel = channel_of(participation)
    models = list(conf.get("models") or [])
    names = condition_names(models)
    rounds = int(conf.get("num_iterations") or 3)
    events = steps.events_of_participation(participation.id)
    titles: Dict[int, str] = {}
    for e in events:
        p = e["payload"]
        for it in (p.get("items") or []) + (p.get("selected_movies") or []):
            if isinstance(it, dict) and it.get("movie_id") is not None and it.get("title"):
                try:
                    titles[int(it["movie_id"])] = str(it["title"])
                except (TypeError, ValueError):
                    pass
    step_list = steps.steps(events, rounds=rounds)
    words = _Words(conf, order, labels, channel, titles, answers_shown, conf.get("prolific_code"))
    start = participation.time_joined
    items, raw = display_items(step_list, words, start)

    status = status_of(participation, now)
    finished = participation.time_finished is not None
    where = None
    if not finished:
        server_events = [{"type": e["type"], "approach_index": e["approach_index"]} for e in events
                         if e["source"] == "server"]
        where = where_now(server_events, conf, order)
        last = max((e["server_ts"] for e in events if e["server_ts"]), default=None)
        ago = int((now - last).total_seconds()) if last else None
        items.append({"kind": "stop", "time": _iso(last), "seq": None,
                      "text": ("In the study now: " if status["key"] == "in_progress" else "Stopped here: ") + where["text"],
                      "detail": None, "movies": None, "ago_s": ago})
        raw.append(None)

    def has_questionnaire(block_index: int) -> bool:
        idx = order[block_index] if block_index < len(order) else block_index
        model = models[idx] if 0 <= idx < len(models) else {}
        return bool(model.get("phase_questionnaire_file") or conf.get("phase_questionnaire_file"))

    tree = step_tree.build(items, raw, rounds=rounds, n_parts=words.n_parts, has_questionnaire=has_questionnaire,
                           finished=finished)

    # the facts box
    study_run = SaeStudyRun.query.filter(SaeStudyRun.participation_id == participation.id).first()
    att_total = att_passed = 0
    if study_run is not None:
        rows = SaeQuestionnaireResponse.query.filter(
            SaeQuestionnaireResponse.study_run_id == study_run.id,
            SaeQuestionnaireResponse.attention_check_passed.isnot(None)).all()
        att_total, att_passed = len(rows), sum(1 for r in rows if r.attention_check_passed)
    check = StudyCompleteness.query.filter(StudyCompleteness.participation_id == participation.id).first()
    n_events = StudyEvent.query.filter(StudyEvent.participation_id == participation.id).count()
    if not finished:
        log = "%d events, not finished" % n_events
    elif check is None:
        log = "%d events, not checked yet" % n_events
    else:
        log = "%d events, %s" % (n_events, "complete" if check.complete else "data missing")
    viewport = next((e["payload"] for e in reversed(events) if e["type"] == "page.viewport"), None)
    end = participation.time_finished
    duration = None
    if start and end:
        duration = "%d minutes" % int(round((end - start).total_seconds() / 60.0))
    elif start:
        duration = "not finished (%d minutes since joining)" % int((now - start).total_seconds() // 60)
    letter_pairs = sorted((labels[i], names[i]) for i in range(min(len(labels), len(names))) if labels[i])
    return {
        "participation_id": participation.id,
        "code": code_of(participation),
        "direct_code": extra.get("participant_code") if channel == "direct" else None,
        "status": status,
        "flag": flag_of(participation),
        "facts": {
            "came_from": "Prolific" if channel == "prolific" else "direct",
            "started": _iso(start),
            "duration": duration,
            "order": " → ".join(names[i] for i in order if i < len(names)) or "not assigned yet",
            "labels": "; ".join("%s = %s" % pair for pair in letter_pairs) or None,
            "attention": ("%d of %d checks passed" % (att_passed, att_total)) if att_total else "no check answered yet",
            "log": log,
            "log_missing": list(check.missing or []) if (check is not None and finished and not check.complete) else [],
            "window": ("%s × %s" % (viewport.get("width"), viewport.get("height"))) if viewport else "not recorded",
        },
        "where": where,
        "steps": items,
        "tree": tree,
        "answers_shown": answers_shown,
    }
