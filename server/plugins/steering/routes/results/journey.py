"""One participant's journey for the results page: every step from the event log (results/steps.py; 2026-11-28).

The timeline is the participant's ``study_event`` rows in the order they happened (the same steps
``scripts/reconstruct_journey.py`` prints from an export); the per-block summary counts the block's events
(results/activity.py). The researcher sees the free text (goals, requests) here: this view reads the live
database, not the anonymised export. The questionnaires' answers are left out while the study is open
(results/dashboard.py).

The participant's page (rebuild of 2026-11-28 to ui_mockups/journey_1440x900.png): its own address, the steps in plain
words (results/participant_view.py), and the participant's rows of the anonymised export as a download.
"""

from flask import Response, abort, g, jsonify, render_template, url_for

from server.platform.auth.access import JSON, PAGE, by_participation_arg, study_required

from server.platform.eventlog.models import StudyEvent
from server.platform.persistence.base_models import Participation, UserStudy
from server.plugins.steering.persistence.models import SaeQuestionnaireResponse, SaeStudyRun

from ...plugin import bp
from ...results import activity, attention_checks, steps
from ...results.analytics import build_prolific_block, safe_parse_json
from ...service.channel import channel_of, extra_of


def _section(step) -> str:
    if step["block"] is None:
        if step["type"].startswith(("elicitation", "consent")) or step["type"] in ("study-started",
                                                                                     "approach-order-assigned"):
            return "START AND MOVIE PICKING"
        if step["type"] in ("final-questionnaire", "study-complete", "completeness-checked"):
            return "FINAL PAGE"
        return "BETWEEN BLOCKS"
    return "BLOCK %d (%s)" % (step["block"], step["approach_id"] or "?")


@bp.route("/journey/<int:participation_id>")
@study_required(JSON, by_participation_arg("participation_id", "sae_steering"), "Participation not found")
def participant_journey(participation_id):
    participation = Participation.query.filter(Participation.id == participation_id).first()
    if not participation:
        return jsonify({"error": "Participation not found"}), 404
    user_study = UserStudy.query.filter(UserStudy.id == participation.user_study_id).first()
    study_config = safe_parse_json(user_study.settings) if user_study else {}
    models = list(study_config.get("models") or [])
    rounds = int(study_config.get("num_iterations") or 3)
    study_run = SaeStudyRun.query.filter(SaeStudyRun.participation_id == participation.id).first()

    events = steps.events_of_participation(participation.id)
    step_list = steps.steps(events, rounds=rounds)
    timeline = [
        {
            "section": _section(s),
            "type": s["type"],
            "seq": s["seq"],
            "source": s["source"],
            "ts": s["time"].isoformat() if s["time"] else None,
            "ts_short": s["time"].strftime("%H:%M:%S") if s["time"] else "-",
            "summary": "%s%s%s%s" % (
                (steps.round_name(s) + ", ") if s["block"] is not None and s["round"] is not None else "",   # "R1, " / "final, "
                s["action"],
                (": " + s["object"]) if s["object"] else "",
                (" — " + s["value"]) if s["value"] else "",
            ),
        }
        for s in step_list
    ]

    # the order the participant met the approaches (the assignment) and the neutral letter of each
    extra = extra_of(participation)
    labels = extra.get("approach_labels") or []
    order = []
    for idx in extra.get("approach_order") or []:
        try:
            m = models[int(idx)]
        except (TypeError, ValueError, IndexError):
            continue
        order.append({"approach_id": m.get("id"), "name": m.get("name"),
                      "label": labels[int(idx)] if int(idx) < len(labels) else None})

    # per block: its counts (results/activity.py block_activity on the block's server events)
    rows = StudyEvent.query.filter(
        StudyEvent.participation_id == participation.id, StudyEvent.source == "server",
        StudyEvent.type.in_(activity.BLOCK_TYPES),
    ).order_by(StudyEvent.seq).all()
    blocks = {}
    for e in rows:
        if e.approach_index is not None:
            blocks.setdefault(e.approach_index, []).append(e)
    approaches = []
    for idx in sorted(blocks):
        a = activity.block_activity(blocks[idx])
        aid = next((e.approach_id for e in blocks[idx] if e.approach_id), None)
        model = next((m for m in models if str(m.get("id")) == str(aid)), {})
        approaches.append({
            "approach_index": idx, "approach_id": aid, "approach_name": model.get("name") or aid,
            "steering_mode": model.get("steering_mode"),
            "label": order[idx]["label"] if idx < len(order) else None,
            "finished": bool(a.get("finished")), "lists": a.get("lists", 0),
            "selected": a.get("selected_confirmed", 0), "rounds": a.get("rounds", 0),
            "rounds_without_change": a.get("rounds_without_change", 0),
            "sliders_moved": a.get("sliders_moved", 0), "searches": a.get("searches", 0),
            "text_applied": a.get("text_applied", 0), "text_found_nothing": a.get("text_found_nothing", 0),
            "requests_removed": a.get("requests_removed", 0),
            "c_requests": a.get("c_requests", 0), "c_more": a.get("c_more", 0), "c_less": a.get("c_less", 0),
            "resets": a.get("resets", 0),
        })

    questionnaire_responses = []
    if study_run is not None:
        for row in SaeQuestionnaireResponse.query.filter(
            SaeQuestionnaireResponse.study_run_id == study_run.id
        ).order_by(SaeQuestionnaireResponse.id).all():
            spec = attention_checks.load_spec(row.questionnaire_file)
            questionnaire_responses.append({
                "response_type": row.response_type,
                "approach_index": row.approach_index,
                "approach_name": row.approach_name,
                "questionnaire_file": row.questionnaire_file,
                "submitted_at": row.submitted_at.isoformat() if row.submitted_at else None,
                "answers": row.answers or {},
                "attention_check_passed": row.attention_check_passed,
                "attention_check_details": attention_checks.failure_details(spec, row.answers or {}),
            })

    joined, finished = participation.time_joined, participation.time_finished
    last = max((e["server_ts"] for e in events if e["server_ts"]), default=None)
    end = finished or last
    duration_sec = int((end - joined).total_seconds()) if joined and end else None
    from ...results.dashboard import answers_shown, journey_without_answers

    return jsonify(journey_without_answers({
        "participation_id": participation.id,
        "study_guid": user_study.guid if user_study else None,
        "participant": {
            "uuid": participation.uuid,
            "email": participation.participant_email,
            "language": participation.language,
            "channel": channel_of(participation),
            "prolific": build_prolific_block(participation.extra_data, study_config),
            "time_joined": joined.isoformat() if joined else None,
            "time_finished": finished.isoformat() if finished else None,
            "approach_order": [o["approach_id"] for o in order],
            "effective_order": [o["name"] for o in order],
            "order": order,
        },
        "questionnaire_responses": questionnaire_responses,
        "timeline": timeline,
        "summary": {
            "approaches": approaches,
            "duration_sec": duration_sec,
            "finished": finished is not None,
            "total_interactions": len(step_list),
            "type_counts": {t: sum(1 for s in step_list if s["type"] == t) for t in sorted({s["type"] for s in step_list})},
        },
    }, open_study=not answers_shown(user_study)))


@bp.route("/results/participant/<int:participation_id>")
@study_required(PAGE, by_participation_arg("participation_id", "sae_steering"))
def participant_page(participation_id):
    """One participant: the facts box and every step in plain words (results/participant_view.py)."""
    from ...results import participant_view
    from ...results.dashboard import answers_shown
    from ...study_config import normalize_study_config
    from .views import study_head

    participation = Participation.query.filter(Participation.id == participation_id).first()
    if participation is None:  # (only reachable with the access checks off, in tests)
        abort(404)
    study = getattr(g, "study", None) or UserStudy.query.filter(UserStudy.id == participation.user_study_id).first()
    conf = normalize_study_config(safe_parse_json(study.settings))
    view = participant_view.build(participation, study, conf, answers_shown(study))
    return render_template(
        "sae_steering_participant.html",
        study=study_head(study),
        view=view,
        dashboard_url=url_for("sae_steering.results", guid=study.guid),
        events_url=url_for("sae_steering.participant_events", participation_id=participation.id),
        flag_url=url_for("sae_steering.flag_participation", participation_id=participation.id),
    )


@bp.route("/results/participant/<int:participation_id>/events")
@study_required(PAGE, by_participation_arg("participation_id", "sae_steering"))
def participant_events(participation_id):
    """The participant's rows of the anonymised export (every file of it, free text withheld, the code of the results
    page). A test or withdrawn participation is in no download (409)."""
    from server.platform.eventlog import export

    from ...service.study_monitor import code_key, code_of, flag_of

    participation = Participation.query.filter(Participation.id == participation_id).first()
    if participation is None:  # (only reachable with the access checks off, in tests)
        abort(404)
    flag = flag_of(participation)
    if flag:
        return jsonify({"error": "this participation is marked as %s: it is left out of every download" % flag}), 409
    study = getattr(g, "study", None) or UserStudy.query.filter(UserStudy.id == participation.user_study_id).first()
    key = code_key()
    files = export.build_export(study.guid, anonymise=True, code_key=key, participation_ids=[participation.id])
    name = "participant_%s_events_anon_v%d.zip" % (code_of(participation, key), export.EXPORT_VERSION)
    response = Response(export.zip_bytes(files), mimetype="application/zip")
    response.headers["Content-Disposition"] = "attachment; filename=%s" % name
    return response
