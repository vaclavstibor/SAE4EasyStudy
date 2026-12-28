"""Participation/session lifecycle helpers."""

import datetime
import json
import logging
import re
import secrets
import time

from flask import request, session

from sqlalchemy.exc import IntegrityError, OperationalError

from server.platform.eventlog.writer import ensure_counter
from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db
from server.plugins.steering.persistence.models import SaeOrderSlot

from ..study_config import approach_naming_of, normalize_study_config
from . import channel
from .assignment import label_mapping, neutral_label, order_for_slot, pick_slot

LOG = logging.getLogger(__name__)


def sync_prolific_session_from_request():
    """Prolific ids of this entry into the session (channel.py). A request without them (a reload,
    a direct link) clears them only when the session holds no participation yet, so a Prolific
    participant who reloads the join link keeps the completion redirect."""
    ids = channel.prolific_ids(request.args)
    if ids is not None:
        session["PROLIFIC_PID"] = ids["pid"]
        session["PROLIFIC_STUDY_ID"] = ids["study_id"]
        session["PROLIFIC_SESSION_ID"] = ids["session_id"]
    elif not session.get("participation_id"):
        session.pop("PROLIFIC_PID", None)
        session.pop("PROLIFIC_STUDY_ID", None)
        session.pop("PROLIFIC_SESSION_ID", None)


def _restore_channel_session(participation):
    """channel, participant code and Prolific ids of ``participation`` into the session."""
    extra = channel.extra_of(participation)
    session["channel"] = channel.channel_of(participation)
    if extra.get("participant_code"):
        session["participant_code"] = extra["participant_code"]
    else:
        session.pop("participant_code", None)
    if session["channel"] == channel.PROLIFIC and extra.get("PROLIFIC_PID"):
        session["PROLIFIC_PID"] = extra["PROLIFIC_PID"]
        session["PROLIFIC_STUDY_ID"] = extra.get("PROLIFIC_STUDY_ID")
        session["PROLIFIC_SESSION_ID"] = extra.get("PROLIFIC_SESSION_ID")


def prolific_participation(user_study_id, pid):
    """The first participation of Prolific participant ``pid`` in the study, else None."""
    if not pid:
        return None
    return (
        Participation.query.filter(
            Participation.user_study_id == user_study_id, Participation.participant_email == pid
        )
        .order_by(Participation.id.asc())
        .first()
    )


def persist_approach_order_on_participation(raw_order, effective_names, model_names):
    participation_id = session.get("participation_id")
    if not participation_id:
        return
    try:
        participation = Participation.query.filter(Participation.id == participation_id).first()
        if participation is None:
            return
        try:
            extra = json.loads(participation.extra_data) if participation.extra_data else {}
            if not isinstance(extra, dict):
                extra = {}
        except Exception:
            extra = {}
        extra["approach_order"] = list(raw_order)
        extra["effective_order"] = list(effective_names)
        extra["model_names"] = list(model_names)
        if session.get("approach_labels"):
            extra["approach_labels"] = list(session["approach_labels"])
        participation.extra_data = json.dumps(extra)
        db.session.commit()
    except Exception as exc:  # pragma: no cover
        db.session.rollback()
        LOG.exception("persist_approach_order_on_participation failed")
        from server.platform.eventlog import outbox

        outbox.note_error("persist-approach-order", str(exc), 0)


def log_approach_order_once(raw_order, models):
    if session.get("approach_order_logged"):
        return
    participation_id = session.get("participation_id")
    if not participation_id:
        return
    if Participation.query.filter(Participation.id == participation_id).first() is None:
        print(
            f"[log_approach_order_once] participation_id={participation_id} gone; "
            "clearing stale session state."
        )
        for key in ("participation_id", "approach_order", "approach_order_logged"):
            session.pop(key, None)
        return
    model_names = [m.get("name", f"Model {i}") for i, m in enumerate(models)]
    effective_names = [models[idx].get("name", f"Model {idx}") for idx in raw_order]
    # Set the flag before record_event because record_event -> ensure_study_run ->
    # _approach_order -> get_effective_models loops back into this function.
    session["approach_order_logged"] = True
    persist_approach_order_on_participation(raw_order, effective_names, model_names)
    from .audit import record_event

    record_event(
        "approach-order-assigned",
        participation_id=participation_id,
        # this is the participation's first server event: it creates the study run (and its study-started event),
        # which must store THIS order, not the configured one (fixed 2026-11-28; before, every run said 0, 1, 2)
        approach_order=list(raw_order),
        raw_payload={
            "approach_order": list(raw_order),
            "model_names": model_names,
            "effective_order": effective_names,
            "approach_labels": session.get("approach_labels"),
            "assignment_slot": session.get("assignment_slot"),
        },
        allow_no_approach=True,
    )


def _is_valid_approach_order(raw_order, count):
    return (
        isinstance(raw_order, list)
        and len(raw_order) == count
        and sorted(int(idx) for idx in raw_order) == list(range(count))
    )


def _load_extra(participation):
    try:
        extra = json.loads(participation.extra_data) if participation.extra_data else {}
    except Exception:
        return {}
    return extra if isinstance(extra, dict) else {}


def assign_counterbalanced(participation, count, now=None):
    """Permuted-block order + neutral-label mapping for one participation (A-10).

    Stored in ``participation.extra_data`` (``assignment_slot``, ``approach_order``,
    ``approach_labels``; ``approach_labels[i]`` is the neutral label of approach i),
    so the export shows them. Idempotent: an existing valid assignment is reused.
    Slots of participants who dropped out are released and re-filled
    (see ``assignment.pick_slot``). Returns ``(raw_order, labels)``.
    """
    extra = _load_extra(participation)
    if (
        extra.get("assignment_slot") is not None
        and _is_valid_approach_order(extra.get("approach_order"), count)
        and isinstance(extra.get("approach_labels"), list)
        and len(extra["approach_labels"]) == count
    ):
        return list(extra["approach_order"]), list(extra["approach_labels"])

    now = now or datetime.datetime.utcnow()
    study = UserStudy.query.filter(UserStudy.id == participation.user_study_id).first()
    seed = "%s" % (study.guid if study is not None else participation.user_study_id)
    slot = claim_slot(participation, now)
    raw_order = order_for_slot(count, seed, slot)
    labels = label_mapping(count, seed, participation.id)
    extra = _load_extra(participation)  # re-read: claim_slot may have touched other rows
    extra["assignment_slot"] = slot
    extra["approach_order"] = list(raw_order)
    extra["approach_labels"] = list(labels)
    participation.extra_data = json.dumps(extra)
    db.session.commit()
    return raw_order, labels


MAX_CLAIM_ATTEMPTS = 50


def _backfill_claims(study_id):
    """Claims for participations of an older database that only have a slot in extra_data."""
    if SaeOrderSlot.query.filter(SaeOrderSlot.user_study_id == study_id).first() is not None:
        return
    for other in Participation.query.filter(Participation.user_study_id == study_id).all():
        extra = _load_extra(other)
        if extra.get("assignment_slot") is None or extra.get("slot_released"):
            continue
        db.session.add(
            SaeOrderSlot(
                user_study_id=study_id,
                slot=int(extra["assignment_slot"]),
                participation_id=other.id,
                claimed_at=other.time_joined or datetime.datetime.utcnow(),
            )
        )
    try:
        db.session.commit()
    except IntegrityError:  # a concurrent request backfilled it
        db.session.rollback()


def claim_slot(participation, now):
    """Atomically claim a slot for ``participation``; returns the slot number.

    The claim is a row in ``sae_order_slot`` guarded by unique keys, so it works the
    same on SQLite and Postgres without table locks. A taken slot makes the INSERT
    fail (``IntegrityError``); we then re-read the claims and try the next free slot.
    The slot of a dropout is taken over with a compare-and-swap UPDATE.
    """
    study_id = participation.user_study_id
    mine = SaeOrderSlot.query.filter(SaeOrderSlot.participation_id == participation.id).first()
    if mine is not None:
        return mine.slot
    _backfill_claims(study_id)
    for attempt in range(MAX_CLAIM_ATTEMPTS):
        claims = (
            db.session.query(SaeOrderSlot, Participation)
            .join(Participation, Participation.id == SaeOrderSlot.participation_id)
            .filter(SaeOrderSlot.user_study_id == study_id)
            .all()
        )
        records = [
            {
                "id": p.id,
                "slot": c.slot,
                "finished": p.time_finished is not None,
                "joined": p.time_joined,
                "released": False,
            }
            for c, p in claims
        ]
        slot, released_ids = pick_slot(records, now)
        try:
            if released_ids:
                # Hand the dropout's slot on: only succeeds while the dropout still holds it.
                done = (
                    SaeOrderSlot.query.filter(
                        SaeOrderSlot.user_study_id == study_id,
                        SaeOrderSlot.slot == slot,
                        SaeOrderSlot.participation_id.in_(released_ids),
                    ).update(
                        {"participation_id": participation.id, "claimed_at": now},
                        synchronize_session=False,
                    )
                )
                if done != 1:
                    db.session.rollback()
                    continue
                for old in Participation.query.filter(Participation.id.in_(released_ids)):
                    old_extra = _load_extra(old)
                    old_extra["slot_released"] = True
                    old.extra_data = json.dumps(old_extra)
            else:
                db.session.add(
                    SaeOrderSlot(
                        user_study_id=study_id,
                        slot=slot,
                        participation_id=participation.id,
                        claimed_at=now,
                    )
                )
            db.session.commit()
            return slot
        except IntegrityError:
            db.session.rollback()  # somebody else took this slot first: look again
        except OperationalError:
            db.session.rollback()  # lock contention: look again
            time.sleep(0.02 * (attempt + 1))
    raise RuntimeError("could not claim an order slot after %d attempts" % MAX_CLAIM_ATTEMPTS)


def _assign_for_session(count):
    """Counterbalanced assignment for the session's participation, else None."""
    participation_id = session.get("participation_id")
    if not participation_id:
        return None
    participation = Participation.query.filter(Participation.id == participation_id).first()
    if participation is None:
        return None
    try:
        raw_order, labels = assign_counterbalanced(participation, count)
    except Exception as exc:  # pragma: no cover
        db.session.rollback()
        print(f"[assign_counterbalanced] failed, falling back to a random order: {exc}")
        return None
    session["assignment_slot"] = _load_extra(participation).get("assignment_slot")
    session["approach_labels"] = labels
    return raw_order


def get_effective_models(conf):
    conf = normalize_study_config(conf)
    models = list(conf.get("models", []))
    if len(models) <= 1 or not conf.get("enable_comparison", False):
        return models

    count = len(models)
    if not conf.get("randomize_approach_order", True):
        raw_order = list(range(count))
        session["approach_order"] = raw_order
        log_approach_order_once(raw_order, models)
        return models

    raw_order = session.get("approach_order")
    if not _is_valid_approach_order(raw_order, count):
        raw_order = _assign_for_session(count)
        if raw_order is None:
            # No participation yet (e.g. a preview): plain random order.
            raw_order = list(range(count))
            secrets.SystemRandom().shuffle(raw_order)
        session["approach_order"] = raw_order
        session.pop("approach_order_logged", None)
        print(f"[get_effective_models] Assigned per-participant approach order: {raw_order}")

    log_approach_order_once(raw_order, models)
    return [models[idx] for idx in raw_order]


def get_approach_labels():
    """The participant's neutral labels (``labels[approach_index]``): from the session,
    else from ``Participation.extra_data`` (a cleared or replaced session cookie)."""
    labels = session.get("approach_labels")
    if isinstance(labels, list) and labels:
        return labels
    participation_id = session.get("participation_id")
    if not participation_id:
        return None
    participation = Participation.query.filter(Participation.id == participation_id).first()
    labels = _load_extra(participation).get("approach_labels") if participation else None
    return labels if isinstance(labels, list) and labels else None


_PLACE_LABEL = re.compile(r"Approach [A-Z]")


def phase_letter(conf, phase_idx):
    """The participant's letter of block ``phase_idx`` ("A", "B", ...) from the per-participant label mapping, or None
    when there is no assignment. The letters are the keys of the final comparison's answers in every study; with
    approach_naming "letters" they are also what the participant reads."""
    models = get_effective_models(conf)
    if len(models) <= 1 or not normalize_study_config(conf).get("randomize_approach_order", True):
        raw_order = list(range(len(models)))
    else:
        raw_order = session.get("approach_order")
    return neutral_label(raw_order, get_approach_labels(), phase_idx, prefix="")


def phase_display_name(conf, phase_idx, fallback=None):
    """What the participant sees as the name of block ``phase_idx``. With approach_naming "letters" (default):
    "Approach A/B" from the per-participant label mapping, so a block is never named after its interface; falls back
    to ``fallback`` (the configured name) when there is no assignment. With "names": the configured name of the
    approach run in that block (e.g. "Slider Approach"), the same name the dashboard and the data use."""
    if approach_naming_of(normalize_study_config(conf)) == "names":
        models = get_effective_models(conf)
        try:
            name = str(models[int(phase_idx)].get("name") or "").strip()
        except (TypeError, ValueError, IndexError, AttributeError):
            return fallback
        # an approach stored without a name carries the label of its place in the configuration ("Approach A"): that
        # is never shown as a name, it would read as, and contradict, the participant's own letter; the letter is shown
        if name and not _PLACE_LABEL.fullmatch(name):
            return name
    letter = phase_letter(conf, phase_idx)
    return ("Approach %s" % letter) if letter else fallback


def phase_name_in_sentence(conf, phase_idx, fallback=None):
    """The block's name inside a sentence ("Questionnaire for ...", "Continue to ..."): a configured name takes the
    article ("the Slider Approach"), a letter label does not ("Approach B")."""
    name = phase_display_name(conf, phase_idx, fallback=fallback)
    if name and approach_naming_of(normalize_study_config(conf)) == "names" and not name.lower().startswith("the "):
        return "the %s" % name
    return name


def ensure_participation_for_guid(guid: str, get_lang, accept_new: bool = True):
    """Create (or keep) the session's participation in study ``guid``.

    Returns ``"ok"``, or for a Prolific PID that already has a participation in this study in another
    session ``"already-completed"`` / ``"already-started"`` (one participation per PID; the caller shows
    a page instead of the study). With ``accept_new`` False (a closed study) a participant who already
    joined still gets in (the same browser, or the same Prolific PID resuming), but no new participation
    is created: ``"closed"``."""
    existing_id = session.get("participation_id")
    if existing_id and session.get("user_study_guid") == guid:
        current = Participation.query.filter(Participation.id == existing_id).first()
        pid = session.get("PROLIFIC_PID")
        if current is not None and (not pid or current.participant_email == pid):
            _restore_channel_session(current)
            return "ok"
        if current is not None:
            # Another Prolific id in a browser that already holds a participation: treat it as a new entry.
            print(f"[ensure_participation_for_guid] session holds participation {existing_id} of another PID")
            current = None
        print(
            f"[ensure_participation_for_guid] Stale participation_id={existing_id} "
            "in session (row missing in DB); regenerating."
        )
        for key in (
            "participation_id",
            "uuid",
            "approach_order",
            "approach_order_logged",
            "approach_labels",
            "assignment_slot",
            "user_study_id",
            "user_study_guid",
        ):
            session.pop(key, None)

    user_study = UserStudy.query.filter(UserStudy.guid == guid).first()
    if not user_study:
        raise ValueError(f"Unknown study guid: {guid}")

    pid = session.get("PROLIFIC_PID")
    earlier = prolific_participation(user_study.id, pid)
    decision = channel.join_decision(earlier, session.get("participation_id"))
    if decision == "resume":
        _restore_channel_session(earlier)
        return "ok"
    if decision != "new":
        LOG.info("Prolific join refused (%s) for an earlier participation %s", decision, earlier.id)
        return decision
    if not accept_new:
        LOG.info("Join refused: study %s is closed to new participants", guid)
        return "closed"

    # A new participation gets a fresh uuid: the export code derives from it (hmac), so two
    # participations of one browser never share a code.
    session["uuid"] = secrets.token_urlsafe(16)

    extra_data = {"channel": channel.PROLIFIC if pid else channel.DIRECT}
    if pid:
        extra_data["PROLIFIC_PID"] = pid
        extra_data["PROLIFIC_STUDY_ID"] = session.get("PROLIFIC_STUDY_ID")
        extra_data["PROLIFIC_SESSION_ID"] = session.get("PROLIFIC_SESSION_ID")
    else:
        extra_data["participant_code"] = channel.new_participant_code()

    participant_email = pid or ""
    participation = Participation(
        participant_email=participant_email,
        user_study_id=user_study.id,
        time_joined=datetime.datetime.utcnow(),
        time_finished=None,
        age_group=None,
        gender=None,
        education=None,
        ml_familiar=None,
        language=get_lang(),
        uuid=session["uuid"],
        extra_data=json.dumps(extra_data),
    )
    db.session.add(participation)
    db.session.flush()
    ensure_counter(participation.id)  # the event seq counter exists before the first event
    db.session.commit()

    session["participation_id"] = participation.id
    session["user_study_id"] = user_study.id
    session["user_study_guid"] = guid
    session.pop("approach_order_logged", None)
    for key in ("approach_order", "approach_labels", "assignment_slot"):
        session.pop(key, None)
    _restore_channel_session(participation)
    return "ok"
