"""Automatic completeness check per participation.

Compares what the study configuration says a finished participation must contain with the
event log: elicitation, every approach with every iteration's list, the approach and final
questionnaires, the end of the study, and a gap-free event sequence (a gap means a lost
write). The verdict is stored (``study_completeness``), announced as a
``completeness-checked`` event after a participation ends, shown in the admin view and
available on the command line (``python -m server.scripts.eventlog completeness``).

Keep this module free of heavy imports.
"""

from __future__ import annotations

import datetime
import json
import logging
from typing import Dict, List, Optional

from server.platform.eventlog import build_envelope, outbox, stage, transaction
from server.platform.eventlog.models import StudyCompleteness, StudyEvent
from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db
from server.platform.shared.common import load_user_study_config

from ..study_config import normalize_study_config
from . import event_types  # noqa: F401  (registers the event schemas)

LOG = logging.getLogger(__name__)
RULES_VERSION = 4  # 2: condition C logs its applied step on every request (example-steering-applied); 3: a block finished early owes its lists up to rounds_used; 4 (2026-12-11): goal_scope study owes one study-goal, selection_scope every_list owes a confirmed selection (preferences-approved) on every list
DEFAULT_ITERATIONS = 3


def _phase_questionnaire(conf: dict, phase: int) -> Optional[str]:
    models = conf.get("models") or []
    model = models[phase] if 0 <= phase < len(models) else {}
    return model.get("phase_questionnaire_file") or conf.get("phase_questionnaire_file")


def evaluate(conf: dict, events: List[dict], pending_in_outbox: int = 0) -> Dict[str, object]:
    """Pure rule check. ``events``: dicts with type, approach_index, iteration, seq (``approach-started`` rows also
    carry the block's ``steering_mode``, ``block-finished-early`` rows its ``rounds_used``)."""
    conf = normalize_study_config(conf)
    models = conf.get("models") or []
    n_models = max(len(models), 1)
    side_by_side = conf.get("comparison_mode") == "side_by_side" and len(models) == 2
    phases = [0] if (side_by_side or len(models) <= 1) else list(range(n_models))
    audited = lambda phase: [0, 1] if side_by_side else [phase]  # noqa: E731
    iterations = int(conf.get("num_iterations") or DEFAULT_ITERATIONS)

    counts: Dict[str, int] = {}
    for e in events:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    have = lambda t, **kw: any(  # noqa: E731
        e["type"] == t and all(e.get(k) == v for k, v in kw.items()) for e in events
    )

    # the block's interface, as the participant met it (the config order is not the participant's order)
    mode_of = {e.get("approach_index"): e.get("steering_mode") for e in events if e["type"] == "approach-started"}

    # a block the participant finished early (2026-12-01) owes the lists of the requests it made (rounds_used), not all
    owed = {e.get("approach_index"): max(1, int(e.get("rounds_used") or 1)) for e in events if e["type"] == "block-finished-early"}

    study_goal = conf.get("goal_scope", "study") == "study"
    monitoring = conf.get("selection_scope", "every_list") == "every_list"

    missing: List[str] = []
    if not have("study-started"):
        missing.append("study-started")
    if len(models) > 1 and not have("approach-order-assigned"):
        missing.append("approach-order-assigned")
    if not have("elicitation-completed"):
        missing.append("elicitation-completed")
    for phase in phases:
        for ai in audited(phase):
            if not have("approach-started", approach_index=ai):
                missing.append("approach %d: approach-started" % ai)
            for k in range(1, min(iterations, owed.get(ai, iterations)) + 1):
                if not have("recommendations-shown", approach_index=ai, iteration=k):
                    missing.append("approach %d iteration %d: recommendations-shown" % (ai, k))
                # condition C: every request logs the step it applied (also with no marks), so a lost write shows
                if mode_of.get(ai) == "examples" and not have("example-steering-applied", approach_index=ai, iteration=k):
                    missing.append("approach %d iteration %d: example-steering-applied" % (ai, k))
            if monitoring:
                # every list opens with the selection step and is confirmed before the next list (the last list
                # confirmed by "Continue to the questionnaire"); the event's iteration is the list on screen
                for k in range(1, min(iterations, owed.get(ai, iterations)) + 2):
                    if not have("preferences-approved", approach_index=ai, iteration=k):
                        missing.append("approach %d list %d: preferences-approved" % (ai, k))
        if conf.get("require_goal") and not study_goal and not have("goal-text", approach_index=phase):
            missing.append("approach %d: goal-text" % phase)
        if not have("approach-complete", approach_index=phase):
            missing.append("approach %d: approach-complete" % phase)
        if _phase_questionnaire(conf, phase) and not have("approach-questionnaire", approach_index=phase):
            missing.append("approach %d: approach-questionnaire" % phase)
    if conf.get("require_goal") and study_goal and not have("study-goal"):
        missing.append("study-goal")
    if conf.get("questionnaire_file") and not have("final-questionnaire"):
        missing.append("final-questionnaire")
    if not have("study-complete"):
        missing.append("study-complete")

    seqs = sorted(e["seq"] for e in events)
    if seqs and seqs != list(range(1, len(seqs) + 1)):
        gaps = sorted(set(range(1, seqs[-1] + 1)) - set(seqs))
        missing.append("event sequence has gaps (lost writes): %s" % gaps[:10])
    if pending_in_outbox:
        missing.append("%d event(s) still in the outbox (replay pending)" % pending_in_outbox)
    return {"complete": not missing, "missing": missing, "counts": counts, "rules_version": RULES_VERSION}


def _load_events(participation_id: int) -> List[dict]:
    rows = (
        db.session.query(StudyEvent.type, StudyEvent.approach_index, StudyEvent.iteration, StudyEvent.seq)
        .filter(StudyEvent.participation_id == participation_id)
        .all()
    )
    events = [{"type": t, "approach_index": a, "iteration": i, "seq": s} for t, a, i, s in rows]
    modes = {
        seq: (payload or {}).get("steering_mode")
        for seq, payload in db.session.query(StudyEvent.seq, StudyEvent.payload)
        .filter(StudyEvent.participation_id == participation_id, StudyEvent.type == "approach-started")
        .all()
    }
    rounds = {
        seq: (payload or {}).get("rounds_used")
        for seq, payload in db.session.query(StudyEvent.seq, StudyEvent.payload)
        .filter(StudyEvent.participation_id == participation_id, StudyEvent.type == "block-finished-early")
        .all()
    }
    for e in events:
        if e["type"] == "approach-started":
            e["steering_mode"] = modes.get(e["seq"])
        elif e["type"] == "block-finished-early":
            e["rounds_used"] = rounds.get(e["seq"])
    return events


def check_participation(participation_id: int, *, persist: bool = True, announce: bool = False) -> dict:
    """Evaluate one participation; optionally store the verdict and announce it as an event."""
    participation = db.session.get(Participation, participation_id)
    if participation is None:
        raise LookupError("participation %s does not exist" % participation_id)
    conf = load_user_study_config(participation.user_study_id)
    verdict = evaluate(conf, _load_events(participation_id), outbox.pending_for(participation_id))
    verdict.update(participation_id=participation_id, user_study_id=participation.user_study_id)
    if persist:
        with transaction():
            row = db.session.get(StudyCompleteness, participation_id)
            if row is None:
                row = StudyCompleteness(participation_id=participation_id)
                db.session.add(row)
            row.study_id = participation.user_study_id
            row.checked_at = datetime.datetime.utcnow()
            row.complete = verdict["complete"]
            row.missing = verdict["missing"]
            row.counts = verdict["counts"]
            row.rules_version = RULES_VERSION
            if announce:
                stage(
                    build_envelope(
                        "completeness-checked",
                        {k: verdict[k] for k in ("complete", "missing", "counts", "rules_version")},
                        participation_id=participation_id,
                        study_id=participation.user_study_id,
                    )
                )
    return verdict


def run_after_participation(participation_id: int) -> Optional[dict]:
    """Called when a participation ends. Never raises: the participant must not be blocked."""
    try:
        verdict = check_participation(participation_id, persist=True, announce=True)
        if not verdict["complete"]:
            LOG.warning("participation %s is INCOMPLETE: %s", participation_id, verdict["missing"])
        return verdict
    except Exception:
        LOG.exception("completeness check failed for participation %s", participation_id)
        outbox.note_error("completeness-check", "check failed for participation %s" % participation_id, 0)
        return None


def check_study(guid: str, recheck: bool = False) -> List[dict]:
    """Verdict per participation of a study (stored verdict, or recomputed with ``recheck``)."""
    study = UserStudy.query.filter(UserStudy.guid == guid).first()
    if study is None:
        raise LookupError("unknown study %r" % guid)
    out = []
    for p in Participation.query.filter(Participation.user_study_id == study.id).order_by(Participation.id):
        stored = db.session.get(StudyCompleteness, p.id)
        if recheck or stored is None:
            v = check_participation(p.id, persist=True, announce=False)
        else:
            v = {
                "participation_id": p.id,
                "complete": stored.complete,
                "missing": list(stored.missing or []),
                "counts": stored.counts or {},
                "rules_version": stored.rules_version,
                "checked_at": stored.checked_at,
            }
        v["finished"] = p.time_finished is not None
        v["joined"] = p.time_joined
        out.append(v)
    return out
