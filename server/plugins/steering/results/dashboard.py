"""The study dashboard's data (rebuild of 2026-11-28 to docs/plan-2026-11-26/ui_mockups/dashboard_1440x900.png).

``dashboard_payload`` is the audited results payload (``analytics.build_results_payload``: every figure as it is) with
these additions: each participant's code (``study_monitor.code_of``) and entry channel, per questionnaire who
reached it and who answered it (``questionnaire_progress``), the planned analysis (``planned``, below) and the size of
the slider catalogue as the log states it (``catalogue``).

What participants ANSWERED is not sent while the study is open (the author's decision, 2026-11-28: results must not
steer decisions about a running study). The answers are, in the payload:

- ``questionnaires[*].fields``: every summary of a questionnaire field (the ratings' means and counts, numeric and
  categorical answers such as the final page's demographics, free comments, and the rankings mapped to approaches);
- ``approaches.ranks``: the final page's rankings by approach (mean rank, how often ranked first);
- ``planned``: every ``values`` entry of the planned analysis (results/planned_analysis.py, 2026-12-17: the tables the
  thesis will report: shares, intervals, tests, rating indices, best and worst).

While the study is open these are removed (``withhold_answers``); what stays of a questionnaire is who answered it
(the number of responses) and its attention checks, and what stays of the planned analysis is its rows and columns
with the number of participants each would use. They are sent once the study is closed (``answers_shown``). The
downloads are not affected: they keep everything at any time.
"""

from __future__ import annotations

import json
from typing import Dict, List

from server.platform.eventlog.models import StudyEvent
from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db

from ..service.channel import extra_of
from ..service.study_monitor import code_key, code_of, condition_names, excluded_ids
from ..study_config import normalize_study_config
from . import planned_analysis
from .analytics import build_results_payload

#: what a participant answered, as parts of the results payload (see the module docstring)
ANSWER_PARTS = ("questionnaires[*].fields", "approaches.ranks", "planned.**.values")
WITHHELD_NOTE = ("Ratings and rankings are not shown while the study is open. The dashboard shows who answered and "
                 "whether the attention checks passed, not what people answered, so that results cannot steer "
                 "decisions about the running study. They appear here when the study is closed, and they are in the "
                 "downloads at any time.")


def answers_shown(study) -> bool:
    """The answers are shown once the study is closed (set up, then closed to new participants)."""
    from server.platform.shared.common import study_state

    return study_state(study) == "closed"


def withhold_answers(payload: dict) -> dict:
    """Remove what the participants answered (ANSWER_PARTS) from a results payload, in place."""
    for group in (payload.get("questionnaires") or {}).values():
        group.pop("fields", None)
    (payload.get("approaches") or {}).pop("ranks", None)
    planned_analysis.without_values(payload.get("planned"))
    return payload


def questionnaire_progress(study_id: int, conf: dict, groups: dict, excluded: List[int]) -> List[dict]:
    """One row per questionnaire of the design (after each approach, then the final page): how many participants
    reached it (from the event log: finished the approach / finished every approach), how many answered it (the
    audited questionnaire monitor's responses) and its attention checks. ``missing`` = reached and not answered
    (still on it, or left there)."""
    models = list(conf.get("models") or [])
    names = condition_names(models)
    q = db.session.query(StudyEvent.participation_id, StudyEvent.type, StudyEvent.approach_id,
                         StudyEvent.approach_index).filter(
        StudyEvent.study_id == study_id, StudyEvent.source == "server",
        StudyEvent.type == "approach-complete")
    if excluded:
        q = q.filter(StudyEvent.participation_id.notin_(excluded))
    reached: Dict[str, set] = {}
    blocks_done: Dict[int, set] = {}
    for pid, _typ, approach_id, approach_index in q.all():
        reached.setdefault(str(approach_id), set()).add(pid)
        blocks_done.setdefault(pid, set()).add(approach_index)
    by_approach = {g.get("approach_id"): g for g in (groups or {}).values() if g.get("approach_id") is not None}
    final_group = next((g for g in (groups or {}).values() if g.get("approach_id") is None), None)

    def row(kind, approach_id, name, file, n_reached, group):
        answered = int((group or {}).get("responses") or 0)
        return {"kind": kind, "approach_id": approach_id, "name": name, "questionnaire_file": file,
                "reached": n_reached, "answered": answered, "missing": max(0, n_reached - answered),
                "attention_passed": int((group or {}).get("attention_passed") or 0),
                "attention_total": int((group or {}).get("attention_total") or 0)}

    out = []
    for i, model in enumerate(models):
        file = model.get("phase_questionnaire_file") or conf.get("phase_questionnaire_file")
        if not file:
            continue
        aid = str(model.get("id") or "approach_%d" % (i + 1))
        out.append(row("approach", aid, names[i], file, len(reached.get(aid, ())), by_approach.get(aid)))
    if conf.get("questionnaire_file") or final_group:
        n_blocks = max(1, len(models))
        n_reached = sum(1 for done in blocks_done.values() if len(done) >= n_blocks)
        out.append(row("final", None, "Final questions", conf.get("questionnaire_file"), n_reached, final_group))
    return out


def catalogue_facts(study_id: int) -> dict:
    """The study's slider catalogue as the log states it (the newest ``study-started`` event): its name, how many
    features have a slider (``controls``) and how many features have a name at all. Empty values before the first
    participant and for the earlier catalogues, which did not log them."""
    row = (StudyEvent.query.filter(StudyEvent.study_id == study_id, StudyEvent.source == "server",
                                   StudyEvent.type == "study-started").order_by(StudyEvent.server_ts.desc()).first())
    p = (row.payload or {}) if row is not None else {}
    return {"catalogue": p.get("catalogue"), "controls": p.get("catalogue_controls"),
            "named_features": p.get("named_features")}


def dashboard_payload(guid: str) -> tuple:
    """(payload, status) for the dashboard (see the module docstring)."""
    payload, status = build_results_payload(guid)
    if status != 200:
        return payload, status
    study = UserStudy.query.filter(UserStudy.guid == guid).first()
    conf = normalize_study_config(json.loads(study.settings or "{}"))
    excluded = excluded_ids(study.id)
    key = code_key()
    parts = {p.id: p for p in Participation.query.filter(Participation.user_study_id == study.id).all()}
    for row in payload.get("participants_table") or []:
        p = parts.get(row["participation_id"])
        extra = extra_of(p)
        row["code"] = code_of(p, key)
        row["channel"] = extra.get("channel") if extra.get("channel") in ("prolific", "direct") else (
            "prolific" if extra.get("PROLIFIC_PID") else "direct")
        row["direct_code"] = extra.get("participant_code")  # the code a direct participant was shown (withdrawals)
        row.pop("email", None)  # the page names people by their code; the Prolific ID stays only for its Find box
        row.pop("uuid", None)
    payload["questionnaire_progress"] = questionnaire_progress(study.id, conf, payload.get("questionnaires"), excluded)
    payload["planned"] = planned_analysis.planned_payload(study, conf, excluded)
    payload["catalogue"] = catalogue_facts(study.id)
    shown = answers_shown(study)
    payload["answers_shown"] = shown
    if not shown:
        withhold_answers(payload)
        payload["answers_note"] = WITHHELD_NOTE
        if payload["planned"].get("applies"):
            payload["planned"]["open_note"] = planned_analysis.OPEN_NOTE
    return payload, 200


def journey_without_answers(journey: dict, open_study: bool) -> dict:
    """The participant journey's JSON (routes/results/journey.py) without the questionnaires' answers while the study
    is open: each response keeps its kind, file, time and attention check; the timeline's questionnaire lines keep
    their action."""
    if not open_study:
        return journey
    for r in journey.get("questionnaire_responses") or []:
        r["answers"] = {}
        r["attention_check_details"] = []  # what was answered on the check item; passed or not stays
        r["answers_withheld"] = True
    for t in journey.get("timeline") or []:
        if t.get("type") in ("approach-questionnaire", "final-questionnaire"):
            t["summary"] = t["summary"].split(" — ", 1)[0] + " — answers shown when the study is closed"
    return journey
