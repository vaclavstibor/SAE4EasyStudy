"""A participant's steps as an outline (the participant page; author, 2026-12-17: "an approach is made of single steps;
show that it is one whole, collapsed, so that one can find one's way").

``build(items, raw, ...)`` takes the flat steps of the page (``participant_view.build``: one display item per step, in
the order it happened) with the raw step of each (``results/steps.py``) and nests them, never changing their order and
never leaving one out:

    Start                      consent, movie picking
    Part k: <approach>         one group per approach, in the participant's order
        Round r                the starting list (round 1), then
            Select             the selections and their confirmation
            Steer              the control actions (slider moves, searches, text requests, marks)
            the list request ("Get Recommendations") and the new list, which ends the round
        Final list             the selection on the last list and its confirmation
        Questionnaire          the questionnaire after the part
    Final page                 the final questions and the end of the study

A step is placed by where it stands in the sequence (the list that was on screen when it happened), not by the block
and round numbers the browser attached to it: browser events arrive late and carry stale numbers. Select and Steer are
runs: if a participant selected again after steering, a second Select follows the Steer, so the order on the page is
the order in the log. Page events (leaving and returning to the page, the window size) are folded into one quiet line
per stretch with their number and the time away; the selection records a pre-fill wrote (not clicks) are folded the
same way. Every group carries a summary line computed from its own steps.

A node is either a display item (``kind`` step / stop) or a group: ``{"kind": "group", "level", "title", "summary",
"time", "seq", "open", "children"}``. ``flat(tree)`` gives the items back in page order (the tests check that it equals
the input). Pure (no Flask, no database).
"""

from __future__ import annotations

import datetime
from typing import Callable, Dict, List, Optional

from .steps import prefill_words

SELECT = {"movie-feedback", "selection-prefilled", "preferences-approved"}
STEER = {"ui-event", "slider-restored-from-history", "feature-search", "text-steering-parsed", "text-clause-removed",
         "global-reset", "example-mark"}
PAGE = {"page.lifecycle", "page.viewport"}
PICKING = {"elicitation-search", "elicitation-pick", "elicitation-completed"}
RUN_TITLE = {"select": "Select", "steer": "Steer", "picking": "Movie picking"}


def _plural(n: int, word: str, many: Optional[str] = None) -> str:
    return "%d %s" % (n, word if n == 1 else (many or word + "s"))


def duration_words(seconds: float) -> str:
    seconds = int(round(max(0.0, seconds)))
    if seconds < 60:
        return "%d s" % seconds
    return "%d min %d s" % (seconds // 60, seconds % 60) if seconds % 60 else "%d min" % (seconds // 60)


def _payload(s: dict) -> dict:
    return s.get("payload") if isinstance(s.get("payload"), dict) else {}


def step_class(s: dict) -> str:
    """select, steer, picking, page, list (a list shown), request (the list request and what the system wrote with it),
    end (the part finished), questionnaire, or other."""
    t = s.get("type")
    if t in SELECT:
        return "select"
    if t == "text-steering-parsed" and _payload(s).get("trigger") == "undo":
        return "request"  # an earlier request put back by Undo: not a new action (the rule of the analysis script)
    if t in STEER:
        return "steer"
    if t in PAGE:
        return "page"
    if t in PICKING:
        return "picking"
    if t == "recommendations-shown":
        return "list"
    if t in ("feature-adjustment", "example-steering-applied", "block-finished-early"):
        return "request"
    if t == "approach-complete":
        return "end"
    if t == "approach-questionnaire":
        return "questionnaire"
    return "other"


def is_prefill_record(s: dict) -> bool:
    return s.get("type") == "movie-feedback" and _payload(s).get("prefilled") is True


# ---- summaries (from a group's own steps) -------------------------------------------------------------------------------


def asked_words(steps_: List[dict]) -> List[str]:
    """Update pressed with nothing waiting: the page asked first (2026-12-29). Not a use of a control; whether a list
    followed is the round's own word ("nothing changed")."""
    n = sum(1 for s in steps_ if s.get("type") == "ui-event" and _payload(s).get("action") == "no-change-asked")
    return ["asked about an update without a change" + (" (%d times)" % n if n > 1 else "")] if n else []


def steering_words(steps_: List[dict]) -> List[str]:
    """What was done on the steer step: the controls (control_words), then the question about an update without a change."""
    return control_words(steps_) + asked_words(steps_)


def used_words(steps_: List[dict]) -> List[str]:
    """As steering_words, with "no control used" when no control was used (the question alone is no use of a control)."""
    return (control_words(steps_) or ["no control used"]) + asked_words(steps_)


def control_words(steps_: List[dict]) -> List[str]:
    """What was done with the controls, in a few words per kind of action."""
    sliders, moves, searches, undo, restored = set(), 0, 0, 0, 0
    text, nothing, removed, marks, unmarked, resets = 0, 0, 0, 0, 0, 0
    for s in steps_:
        t, p = s.get("type"), _payload(s)
        if t == "ui-event":
            if p.get("action") == "slider-change":
                sliders.add(str(p.get("feature_id")))
                moves += 1
            elif p.get("action") == "undo":
                undo += 1
        elif t == "slider-restored-from-history":
            restored += 1
        elif t == "feature-search":
            searches += 1
        elif t == "text-steering-parsed" and p.get("trigger") != "undo":   # the main button sends new text too
            if p.get("changed") is False:
                nothing += 1
            else:
                text += 1
        elif t == "text-clause-removed":
            removed += 1
        elif t == "global-reset":
            if p.get("scope") == "text-request":
                removed += 1
            else:
                resets += 1
        elif t == "example-mark":
            if p.get("direction") in (1, -1):
                marks += 1
            else:
                unmarked += 1
    out = []
    if sliders:
        out.append(_plural(len(sliders), "slider") + " moved" + (" (%d slider events)" % moves if moves > len(sliders) else ""))
    if searches:
        out.append(_plural(searches, "concept search", "concept searches"))
    if restored:
        out.append(_plural(restored, "slider") + " restored")
    if text:
        out.append(_plural(text, "text request"))
    if nothing:
        out.append(_plural(nothing, "text request") + " found nothing")
    if removed:
        out.append(_plural(removed, "text clause") + " removed")
    if marks:
        out.append(_plural(marks, "mark"))
    if unmarked:
        out.append(_plural(unmarked, "mark") + " removed")
    if resets:
        out.append(_plural(resets, "reset"))
    if undo:
        out.append(_plural(undo, "undo", "undos"))
    return out


def selected_count(steps_: List[dict]) -> Optional[int]:
    """Movies selected on the list of a round: the confirmation's own count when it carries one, else the selections
    minus the unselections; None when the round has no selection step."""
    confirms = [s for s in steps_ if s.get("type") == "preferences-approved"]
    if confirms:
        n = _payload(confirms[-1]).get("n_selected")
        if isinstance(n, int) and not isinstance(n, bool):
            return n
    feedback = [s for s in steps_ if s.get("type") == "movie-feedback"]
    if not feedback:
        return 0 if confirms else None
    return max(0, sum(1 if _payload(s).get("action") == "like" else -1 for s in feedback))


def selection_words(steps_: List[dict]) -> List[str]:
    out = []
    n = selected_count(steps_)
    if n is not None:
        out.append("%d selected" % n)
    filled = [s for s in steps_ if s.get("type") == "selection-prefilled"]
    if filled:
        src = _payload(filled[-1]).get("source_approach_index")
        out.append("filled in from part %s" % (src + 1 if isinstance(src, int) and not isinstance(src, bool) else "?"))
    for s in steps_:
        if s.get("type") == "preferences-approved":
            words = prefill_words(_payload(s))
            if words:
                out.append(words)
    return out


def away_seconds(steps_: List[dict]) -> float:
    """Time away from the page within a stretch of page events: from each "hidden" to the next "visible" or "load"."""
    total, left = 0.0, None
    for s in steps_:
        if s.get("type") != "page.lifecycle" or not isinstance(s.get("time"), datetime.datetime):
            continue
        state = _payload(s).get("state")
        if state == "hidden":
            left = left or s["time"]
        elif state in ("visible", "load") and left is not None:
            total += max(0.0, (s["time"] - left).total_seconds())
            left = None
    return total


def _minutes(steps_: List[dict]) -> Optional[str]:
    times = [s["time"] for s in steps_ if isinstance(s.get("time"), datetime.datetime)]
    if not times:
        return None
    end = next((s["time"] for s in steps_ if s.get("type") == "approach-complete"
                and isinstance(s.get("time"), datetime.datetime)), max(times))
    return "%.1f min" % (max(0.0, (end - min(times)).total_seconds()) / 60.0)


# ---- the outline ------------------------------------------------------------------------------------------------------


class _Outline:
    def __init__(self, rounds: int, n_parts: int, has_questionnaire: Callable[[int], bool]):
        self.rounds, self.n_parts, self.has_questionnaire = rounds, n_parts, has_questionnaire
        self.top: List[dict] = []
        self.own: Dict[int, List[dict]] = {}       # id(group) -> the raw steps under it (for the summaries)
        self.items: Dict[int, List[dict]] = {}     # id(group) -> the display items under it
        self.section = self.sub = self.run = self.fold = None
        self.part_index = -1          # 0-based index of the part the outline is in
        self.round_no = 0             # the list on screen in the part (0 before the first)
        self.pending = None           # (list number, final?) of the round that the next step opens
        self.after_complete = False   # the part's approach-complete was seen
        self.study_parts_done = False
        self.per_list: Dict[int, List[int]] = {}   # id(part) -> selected per list, in order

    # -- groups
    def _group(self, level: str, title: str, parent: Optional[dict], item: Optional[dict] = None) -> dict:
        g = {"kind": "group", "level": level, "title": title, "summary": "", "time": (item or {}).get("time"),
             "seq": (item or {}).get("seq") if level == "part" else None, "open": False, "children": []}
        self.own[id(g)], self.items[id(g)] = [], []
        (parent["children"] if parent is not None else self.top).append(g)
        g["_parent"] = parent
        return g

    def _put(self, container: Optional[dict], item: dict, s: dict) -> None:
        (container["children"] if container is not None else self.top).append(item)
        g = container
        while g is not None:
            self.own[id(g)].append(s)
            self.items[id(g)].append(item)
            if g["time"] is None:
                g["time"] = item.get("time")
            g = g["_parent"]

    def _open_section(self, level: str, title: str, item: Optional[dict] = None) -> None:
        self.section = self._group(level, title, None, item)
        self.sub = self.run = self.fold = None

    def _open_sub(self, level: str, title: str) -> None:
        self.sub = self._group(level, title, self.section)
        self.run = self.fold = None

    def _open_pending(self) -> None:
        n, final = self.pending
        self.pending = None
        self.round_no = n
        self._open_sub("final-list" if final else "round", "Final list" if final else "Round %d" % n)

    # -- one step
    def add(self, item: dict, s: Optional[dict]) -> None:
        if item.get("kind") == "stop" or s is None:
            self.top.append(item)
            return
        if item.get("kind") == "part":
            self._open_section("part", item["text"], item)
            self.own[id(self.section)].append(s)
            self.part_index += 1
            self.round_no, self.pending, self.after_complete = 0, None, False
            return
        t, cls = s.get("type"), step_class(s)
        if self.section is None:
            self._open_section("start", "Start")
        if self.section["level"] != "final-page" and (t in ("final-questionnaire", "study-complete") or self.study_parts_done):
            self._open_section("final-page", "Final page")
        level = self.section["level"]
        if level == "part":
            self._in_part(item, s, t, cls)
        else:
            self._in_plain_section(item, s, cls)

    def _in_plain_section(self, item: dict, s: dict, cls: str) -> None:
        """Start and Final page: rows, with the movie picking as a run and the page events folded."""
        if cls == "page":
            self._page(item, s, self.run or self.section)
            return
        self.fold = None
        if cls == "picking":
            if self.run is None or self.run["level"] != "picking":
                self.run = self._group("picking", RUN_TITLE["picking"], self.section)
            self._put(self.run, item, s)
            return
        self.run = None
        self._put(self.section, item, s)

    def _in_part(self, item: dict, s: dict, t: str, cls: str) -> None:
        if cls == "list" and not self.after_complete:
            n = s.get("round") or (self.round_no + 1)
            final = bool(s.get("final"))
            if self.pending is not None and n > self.pending[0]:
                self._open_pending()  # a round without a single step of its own between two lists
            if self.sub is None and self.pending is None and n <= 1:
                self.round_no = 1
                self._open_sub("round", "Round 1")
                item["label"] = "Starting list shown: list %d of %d" % (n, self.rounds + 1)
            elif n > self.round_no:
                if self.sub is None:  # the part's earlier lists are not in the log
                    self.round_no = n - 1
                    self._open_sub("round", "Round %d" % (n - 1))
                item["label"] = ("Final list shown: list %d of %d" if final else "New list shown: list %d of %d") % (
                    n, self.rounds + 1)
                self.run = self.fold = None
                self._put(self.sub, item, s)
                self.pending = (n, final)
                return
            self.run = self.fold = None
            self._put(self.sub, item, s)
            return
        if self.after_complete:
            if self.sub is None or self.sub["level"] != "questionnaire":
                self._open_sub("questionnaire", "Questionnaire")
            if cls == "page":
                self._page(item, s, self.sub)
            else:
                self.fold = None
                self._put(self.sub, item, s)
            if cls == "questionnaire" and self.part_index >= self.n_parts - 1:
                self.study_parts_done = True
            return
        if cls == "end":
            if self.pending is not None:
                self._open_pending()
            self.run = self.fold = None
            self._put(self.sub if self.sub is not None else self.section, item, s)
            self.after_complete = True
            self.sub = self.run = self.fold = None
            if not self.has_questionnaire(self.part_index) and self.part_index >= self.n_parts - 1:
                self.study_parts_done = True
            return
        if self.pending is not None:
            self._open_pending()
        if self.sub is None:
            if cls in ("select", "steer", "request") or t == "sliders-shown":
                self.round_no = max(1, self.round_no)
                self._open_sub("round", "Round %d" % self.round_no)
            else:  # before the first list: the goal of the part, page events
                if cls == "page":
                    self._page(item, s, self.section)
                else:
                    self.fold = None
                    self._put(self.section, item, s)
                return
        if cls == "page":
            self._page(item, s, self.run or self.sub)
            return
        if cls in ("select", "steer"):
            if self.run is None or self.run["level"] != cls:
                self.run = self._group(cls, RUN_TITLE[cls], self.sub)
                self.fold = None
            if is_prefill_record(s):
                if self.fold is None or self.fold["level"] != "prefill":
                    self.fold = self._group("prefill", "Selection records of the pre-fill", self.run)
                self._put(self.fold, item, s)
            else:
                self.fold = None
                self._put(self.run, item, s)
            return
        self.run = self.fold = None
        self._put(self.sub, item, s)

    def _page(self, item: dict, s: dict, container: Optional[dict]) -> None:
        if self.fold is None or self.fold["level"] != "quiet" or self.fold["_parent"] is not container:
            self.fold = self._group("quiet", "Page events", container)
        self._put(self.fold, item, s)

    # -- summaries and which groups are open
    def finish(self, finished: bool) -> List[dict]:
        self._summarise(self.top, None)
        groups = [n for n in self.top if n.get("kind") == "group"]
        parts = [g for g in groups if g["level"] == "part"]
        if finished:
            if parts:
                parts[-1]["open"] = True
        elif groups:
            last = groups[-1]
            last["open"] = True
            subs = [n for n in last["children"] if n.get("kind") == "group" and n["level"] != "quiet"]
            if subs:
                subs[-1]["open"] = True
        self._strip(self.top)
        return self.top

    def _strip(self, nodes: List[dict]) -> None:
        for n in nodes:
            if n.get("kind") == "group":
                n.pop("_parent", None)
                self._strip(n["children"])

    def _summarise(self, nodes: List[dict], part: Optional[dict]) -> None:
        for n in nodes:
            if n.get("kind") != "group":
                continue
            own, level = self.own[id(n)], n["level"]
            self._summarise(n["children"], n if level == "part" else part)
            if level in ("select", "steer", "picking"):
                n["open"] = True  # seen as soon as the round is opened; still collapsible
            n["summary"] = " \u00b7 ".join(x for x in self._words(n, own, part) if x)

    def _words(self, n: dict, own: List[dict], part: Optional[dict]) -> List[str]:
        level = n["level"]
        types = [s.get("type") for s in own]
        if level == "quiet":
            away = away_seconds(own)
            return [_plural(len(own), "page event"), ("away for %s" % duration_words(away)) if away >= 1 else ""]
        if level == "prefill":
            return ["%s, not clicks" % _plural(len(own), "record")]
        if level == "start":
            done = [s for s in own if s.get("type") == "elicitation-completed"]
            picked = (len(_payload(done[-1]).get("selected_movies") or []) if done
                      else max(0, sum(1 if _payload(s).get("action") == "select" else -1 for s in own
                                      if s.get("type") == "elicitation-pick")))
            return ["consent given" if "consent-given" in types else "",
                    (_plural(picked, "movie") + (" picked" if done else " picked so far")) if done or picked else "",
                    "goal stated" if "study-goal" in types else ""]
        if level == "picking":
            return [_plural(types.count("elicitation-search"), "search", "searches") if "elicitation-search" in types else "",
                    _plural(types.count("elicitation-pick"), "pick") if "elicitation-pick" in types else "",
                    "confirmed" if "elicitation-completed" in types else ""]
        if level == "select":
            return selection_words(own) + (["confirmed"] if "preferences-approved" in types else ["not confirmed yet"])
        if level == "steer":
            return used_words(own)
        if level == "round":
            n_sel = selected_count(own)
            if part is not None and n_sel is not None:
                self.per_list.setdefault(id(part), []).append(n_sel)
            out = selection_words(own) + steering_words(own)
            requests = [s for s in own if s.get("type") == "feature-adjustment"]
            shown = [s for s in own if s.get("type") == "recommendations-shown" and (s.get("round") or 0) > 1]
            if "block-finished-early" in types:
                out.append("finished the part early")
            elif requests:
                unchanged = _payload(requests[-1]).get("steering_changed") is False
                out.append(("nothing changed, " if unchanged else "") + (
                    "list %s shown" % shown[-1].get("round") if shown else "list request sent"))
            else:
                out.append("no list request yet")
            return out
        if level == "final-list":
            n_sel = selected_count(own)
            if part is not None and n_sel is not None:
                self.per_list.setdefault(id(part), []).append(n_sel)
            final = [s for s in own if s.get("type") == "preferences-approved" and _payload(s).get("is_final_confirmation")]
            out = selection_words(own)
            if final:
                liked = _payload(final[-1]).get("liked_movies")
                out.append("final selection confirmed" + (" (%d in this part)" % len(liked) if isinstance(liked, list) else ""))
            else:
                out.append("not confirmed yet")
            return out
        if level == "questionnaire":
            answered = [it for it, s in zip(self.items[id(n)], own) if s.get("type") == "approach-questionnaire"]
            return [answered[-1]["text"].split(": ", 1)[-1] if answered else "not answered yet"]
        if level == "final-page":
            done = [it for it, s in zip(self.items[id(n)], own) if s.get("type") == "study-complete"]
            return ["final questions answered" if "final-questionnaire" in types else "final questions not answered yet",
                    (done[-1]["text"][:1].lower() + done[-1]["text"][1:]) if done else ""]
        if level == "part":
            requests = types.count("feature-adjustment")
            per_list = self.per_list.get(id(n), [])
            sel = ""
            if per_list:
                sel = "selected %s" % (" + ".join(str(x) for x in per_list) + (" = %d" % sum(per_list) if len(per_list) > 1 else ""))
            steer = [s for s in own if step_class(s) == "steer"]
            return [_plural(requests, "round") if requests else "no list request yet", sel,
                    ", ".join(used_words(steer)), _minutes(own) or "",
                    "finished early" if "block-finished-early" in types else ""]
        return []


def build(items: List[dict], raw: List[Optional[dict]], *, rounds: int = 3, n_parts: int = 1,
          has_questionnaire: Optional[Callable[[int], bool]] = None, finished: bool = False) -> List[dict]:
    """The outline of a participant's steps (see the module docstring). ``raw[i]`` is the raw step of ``items[i]``
    (None for the closing "stopped here" item)."""
    outline = _Outline(int(rounds), max(1, int(n_parts)), has_questionnaire or (lambda index: True))
    for item, s in zip(items, raw):
        outline.add(item, s)
    return outline.finish(finished)


def flat(tree: List[dict]) -> List[dict]:
    """The display items of an outline in page order; a part group stands for its own header item."""
    out: List[dict] = []
    for n in tree:
        if n.get("kind") == "group":
            if n["level"] == "part":
                out.append(n)
            out.extend(flat(n["children"]))
        else:
            out.append(n)
    return out
