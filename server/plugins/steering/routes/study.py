"""Participation flow and phase transition endpoints."""

import json

from flask import abort, redirect, render_template, request, session, url_for

from server.platform.persistence.base_models import UserStudy
from server.platform.shared.common import (
    get_tr,
    load_user_study_config,
    load_user_study_config_by_guid,
    multi_lang,
)

from ..constants import PLUGIN_NAME
from ..paths import ensure_questionnaire_cached
from ..plugin import bp, get_lang, languages
from ..service import assignment, audit, block_finish, channel, goals, ranking, recall, selections
from ..service.participation import (
    ensure_participation_for_guid,
    get_approach_labels,
    get_effective_models,
    phase_display_name,
    phase_letter,
    phase_name_in_sentence,
    sync_prolific_session_from_request,
)
from ..study_config import (
    approach_label,
    approach_naming_of,
    get_active_model_config,
    get_phase_questionnaire_filename,
    model_page_control,
    normalize_study_config,
)


def get_min_resolution_settings(conf):
    min_resolution_cfg = (
        conf.get("min_resolution") if isinstance(conf.get("min_resolution"), dict) else {}
    )

    def safe_int(value, fallback):
        try:
            return int(value)
        except (TypeError, ValueError):
            return fallback

    width = safe_int(
        conf.get("min_resolution_width", conf.get("min_width", min_resolution_cfg.get("width"))),
        1280,
    )
    height = safe_int(
        conf.get("min_resolution_height", conf.get("min_height", min_resolution_cfg.get("height"))),
        720,
    )
    error_message = conf.get(
        "min_resolution_error",
        (
            f"This study requires at least {width}x{height} resolution. "
            "Please resize your browser window (or switch to a larger screen) "
            "before continuing."
        ),
    )
    return width, height, error_message


def _get_current_study_guid() -> str:
    guid = session.get("user_study_guid", "")
    if guid:
        return guid
    try:
        user_study = UserStudy.query.filter(UserStudy.id == session.get("user_study_id")).first()
        if user_study:
            return user_study.guid
    except Exception:
        pass
    return ""


def questionnaire_exists(conf):
    if not conf or "questionnaire_file" not in conf:
        return False
    return ensure_questionnaire_cached(_get_current_study_guid(), conf.get("questionnaire_file"))


def phase_questionnaire_exists(conf, phase_idx=None):
    phase_questionnaire_file = get_phase_questionnaire_filename(conf, phase_idx)
    if not phase_questionnaire_file:
        return False
    return ensure_questionnaire_cached(_get_current_study_guid(), phase_questionnaire_file)


def _extract_questionnaire_answers(form) -> dict:
    answers = {}
    for key, value in form.items():
        if key in {"final_questionnaire_data", "csrf_token"}:
            continue
        answers[key] = value
    return answers


def _finalize_study_completion() -> None:
    participation_id = session.get("participation_id")
    if participation_id is None:
        return
    # Run, participation.time_finished and the study-complete event commit together.
    audit.complete_study_run(participation_id)


@bp.route("/join", methods=["GET"])
@multi_lang
def join():
    if "guid" not in request.args:
        abort(400, "GUID must be provided")
    guid = request.args.get("guid")
    if request.args.get("preview") is not None and not _preview_requested():
        # the preview as a participant is the study's creator's or an administrator's (server/platform/auth/access.py)
        from server.platform.auth.access import PAGE, account, login_answer, not_found_answer

        return login_answer(PAGE) if account() is None else not_found_answer(PAGE)
    conf = normalize_study_config(load_user_study_config_by_guid(guid))
    if conf.get("skip_participation_details", True):
        if _preview_requested():
            # A preview always starts a fresh (test) participation in this browser.
            for key in PREVIEW_FRESH_KEYS:
                session.pop(key, None)
        sync_prolific_session_from_request()
        # A deactivated ("closed") study takes no new participants on either channel, as the platform's own
        # join page refuses it; a participant who already joined keeps going (only a new participation is
        # refused), and a logged-in researcher's preview (a test participation) still opens.
        study = UserStudy.query.filter(UserStudy.guid == guid).first()
        open_to_new = bool(study is not None and study.active) or _preview_requested()
        outcome = ensure_participation_for_guid(guid, get_lang, accept_new=open_to_new)
        if outcome in ("already-completed", "already-started", "closed"):
            # One participation per Prolific ID (service/channel.py); a closed study.
            return render_template(
                "participation_refused.html",
                title="This study is closed" if outcome == "closed" else "You have already taken part",
                reason=outcome,
                prolific=bool(session.get("PROLIFIC_PID")),
                completion_url=channel.completion_url(conf.get("prolific_code"))
                if outcome == "already-completed"
                else None,
            )
        _start_preview_if_requested(conf)
        return redirect(url_for(f"{PLUGIN_NAME}.on_joined", **request.args))
    return redirect(
        url_for(
            "utils.join",
            continuation_url=url_for(f"{PLUGIN_NAME}.on_joined"),
            # the shared join page continues to this plugin, whatever the link says
            **{k: v for k, v in request.args.items() if k != "continuation_url"},
        )
    )


def questionnaire_continuation():
    """Where a questionnaire page posts when its link names no address inside this app (participant_flow/routes.py):
    the participant's next step, as next_phase and finish_user_study set it (an approach's questionnaire while a
    block change is pending, else the final questionnaire)."""
    if "pending_next_phase" in session:
        return url_for(f"{PLUGIN_NAME}._advance_phase")
    return url_for(f"{PLUGIN_NAME}._complete_study")


PREVIEW_FRESH_KEYS = (
    "participation_id", "uuid", "approach_order", "approach_order_logged", "approach_labels", "assignment_slot",
    "user_study_id", "user_study_guid", "current_phase", "iteration", "goals_by_phase", "study_goal", "list_selection",
    "last_text_steering", "text_requests",
    "PROLIFIC_PID", "PROLIFIC_STUDY_ID", "PROLIFIC_SESSION_ID", "channel", "participant_code",
)


def _preview_requested():
    """A preview link (``preview=<approach index>``) opened by the study's creator or an administrator."""
    if request.args.get("preview") is None:
        return False
    from server.platform.auth.access import account, can_manage, study_by_guid

    if account() is None:  # a participant: never a preview (also with LOGIN_DISABLED)
        return False
    return can_manage(study_by_guid(request.args.get("guid"), PLUGIN_NAME))


def _start_preview_if_requested(conf):
    """Admin 'preview as participant' (join link with preview=<approach index>; the study's creator or an
    administrator only, see _preview_requested):
    the participation is flagged as a test (left out of every export and count, holds no order slot)
    and the previewed approach comes first."""
    if not _preview_requested():
        return
    raw = request.args.get("preview")
    models = conf.get("models") or []
    try:
        first = int(raw)
    except (TypeError, ValueError):
        return
    if not 0 <= first < len(models):
        return
    from server.platform.persistence.base_models import Participation
    from server.platform.persistence.db import db

    participation = db.session.get(Participation, session.get("participation_id"))
    if participation is None:
        return
    extra = channel.extra_of(participation)
    extra.update({"test": True, "preview": True})
    order = [first] + [i for i in range(len(models)) if i != first]
    study = db.session.get(UserStudy, participation.user_study_id)
    labels = assignment.label_mapping(len(models), study.guid if study else "", participation.id)
    extra.update({"approach_order": order, "approach_labels": labels})
    participation.extra_data = json.dumps(extra)
    db.session.commit()
    session["approach_order"] = order
    session["approach_labels"] = labels
    session.pop("approach_order_logged", None)


@bp.route("/on-joined", methods=["GET", "POST"])
def on_joined():
    return redirect(url_for(f"{PLUGIN_NAME}.study_intro"))


@bp.route("/study-intro", methods=["GET"])
def study_intro():
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    tr = get_tr(languages, get_lang())

    models = get_effective_models(conf)
    comparison_mode = conf.get("comparison_mode", "side_by_side")
    num_phases = len(models) if comparison_mode == "sequential" else 1
    num_iterations = conf.get("num_iterations", 3)
    min_resolution_width, min_resolution_height, min_resolution_error = get_min_resolution_settings(
        conf
    )
    has_questionnaire = (
        bool(conf.get("questionnaire_file"))
        or bool(conf.get("phase_questionnaire_file"))
        or any(
            model.get("phase_questionnaire_file") or conf.get("phase_questionnaire_file")
            for model in models
        )
    )

    steering_label_a = ""
    steering_label_b = ""
    if num_phases > 1 and len(models) >= 2:
        mode_a = models[0].get("steering_mode", conf.get("steering_mode", "sliders"))
        mode_b = models[1].get("steering_mode", conf.get("steering_mode", "sliders"))
        steering_labels = {
            "sliders": "sliders",
            "text": "text input",
            "both": "sliders + text",
            "none": "movie selection only",
        }
        steering_label_a = steering_labels.get(mode_a, mode_a)
        steering_label_b = steering_labels.get(mode_b, mode_b)

    custom_intro_html = None
    if "text_overrides" in conf and "study_intro" in conf["text_overrides"]:
        custom_intro_html = conf["text_overrides"]["study_intro"]

    params = {
        "title": conf.get("study_title", tr("sae_steering_title")),
        "subtitle": conf.get("study_subtitle", "Interactive Recommendation Study"),
        "custom_intro_html": custom_intro_html,
        "time_estimate": conf.get("time_estimate", "10-15 minutes"),
        "start_button_text": conf.get("start_button_text", "Continue"),
        "num_phases": num_phases,
        "num_iterations": num_iterations,
        "has_questionnaire": has_questionnaire,
        "min_resolution_width": min_resolution_width,
        "min_resolution_height": min_resolution_height,
        "min_resolution_error": min_resolution_error,
        "steering_label_a": steering_label_a,
        "steering_label_b": steering_label_b,
        # The two consent sentences that depend on the entry path (service/channel.py); the rest is shared.
        "channel": session.get("channel") or channel.DIRECT,
        "participant_code": session.get("participant_code") if session.get("channel") != channel.PROLIFIC else None,
        "consent_compensation": channel.CONSENT_COMPENSATION[
            channel.PROLIFIC if session.get("channel") == channel.PROLIFIC else channel.DIRECT
        ],
        "consent_withdrawal": channel.CONSENT_WITHDRAWAL[
            channel.PROLIFIC if session.get("channel") == channel.PROLIFIC else channel.DIRECT
        ],
        "notes": conf.get(
            "intro_notes",
            [
                "There are no right or wrong answers (except for attention checks).",
                "Your data is anonymous and used for research purposes only.",
            ],
        ),
        "study_parts": [
            {
                "title": "Preference elicitation",
                "description": (
                    "Choose a few movies you like so the system can estimate "
                    "your starting taste profile."
                ),
            },
            {
                "title": "Implicit feedback approach",
                "description": (
                    "Refine recommendations without sliders; the system learns "
                    "from your interactions with shown movies."
                ),
            },
            {
                "title": "Explicit feedback approach",
                "description": (
                    "Refine recommendations by directly adjusting steering "
                    "sliders representing interpretable features."
                ),
            },
            {
                "title": "Questionnaires",
                "description": (
                    "When an approach or the full study ends, you will "
                    "continue to the relevant questionnaire automatically."
                ),
            },
        ],
        "continuation_url": url_for(
            "utils.preference_elicitation",
            continuation_url=url_for(f"{PLUGIN_NAME}.show_features"),
            consuming_plugin=PLUGIN_NAME,
            initial_data_url=url_for(f"{PLUGIN_NAME}.get_initial_data"),
            search_item_url=url_for(f"{PLUGIN_NAME}.item_search"),
        ),
    }
    return render_template("study_intro.html", **params)


@bp.route("/show-features", methods=["GET"])
def show_features():
    selected_movies_raw = request.args.get("selectedMovies", "")
    selected_indices = [int(movie) for movie in selected_movies_raw.split(",") if movie]

    from server.plugins.utils.data_loading import load_ml_dataset

    loader = load_ml_dataset()
    selected_movies = []
    for idx in selected_indices:
        movie_id = loader.movie_index_to_id.get(idx)
        selected_movies.append(int(movie_id) if movie_id is not None else idx)

    session["elicitation_selected_movies"] = selected_movies
    session["iteration"] = 1
    session["cumulative_adjustments"] = {}
    session["feature_adjustments"] = {}
    session["user_touched_features"] = []
    session["boosted_liked_ids"] = []
    session["current_phase"] = 0
    session["phase_data"] = {}
    session["seen_movies_per_phase"] = {}
    session["persistent_liked_by_phase"] = {}
    session["shown_sliders_per_phase"] = {}
    session["steered_sliders_per_phase"] = {}
    session["last_shown_movies_per_phase"] = {}
    session["goals_by_phase"] = {}
    session.pop(goals.SESSION_STUDY_KEY, None)
    session.pop(selections.SESSION_KEY, None)
    session.pop(selections.PREFILL_KEY, None)
    session["iteration_preferences_approved"] = False
    session["iteration_locked_final"] = False
    # Fresh study start — drop any text-steering payload from a previous
    # study so the (guid, phase) scope guard doesn't have to do any work.
    session.pop("last_text_steering", None)
    session.pop("text_requests", None)  # condition T: the block's requests start empty
    session.pop("last_example_steering", None)

    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    get_effective_models(conf)

    participation_id = session.get("participation_id")
    if participation_id:
        approach_order = session.get("approach_order")
        audit.ensure_study_run(participation_id, approach_order=approach_order)
        audit.record_elicitation_completed(selected_movies, participation_id=participation_id)
        audit.ensure_approach_run(
            participation_id,
            approach_index=0,
            conf=conf,
            approach_order=approach_order,
        )
    return redirect(url_for(f"{PLUGIN_NAME}.goal"))


def _set_approach_questionnaire_context(conf, phase):
    """Goal and neutral name for the block's questionnaire (item G1 shows the goal again). With goal_scope "study" the
    goal is the study's one goal and its label says just "Your goal"; with "block" it is the block's own goal. A study
    without a goal (require_goal false) drops the goal reminder and item G1 from the page (GOAL_ASKED)."""
    approach = phase_name_in_sentence(conf, phase, fallback=approach_label(phase)) or ""
    session["questionnaire_context"] = {
        "APPROACH": approach,
        "GOAL": goals.goal_for_block(conf, phase) or "(no goal was stated)",
        "GOAL_LABEL": "Your goal" if goals.scope_of(conf) == "study" else "Your goal for %s" % approach,
        "GOAL_ASKED": goals.goal_required(conf),
    }


def _block_letters(conf):
    """The neutral letter of each block in the order the participant met them (e.g. ["B", "A", "C"]): the keys of the
    final comparison's answers, whatever name the participant reads (approach_naming)."""
    letters = []
    for phase in range(len(get_effective_models(conf))):
        letter = phase_letter(conf, phase)
        if not letter:  # no assignment: the letter of the block's place, as the name without an assignment
            letter = approach_label(phase).replace("Approach ", "", 1).strip()
        letters.append(letter)
    return letters


def _block_names(conf):
    """{letter: name} for the final comparison of a study that shows the approaches by name (approach_naming "names"),
    else None (the options then read "Approach A", ...)."""
    if approach_naming_of(conf) != "names":
        return None
    letters = _block_letters(conf)
    return {letter: phase_display_name(conf, phase, fallback=approach_label(phase)) or approach_label(phase)
            for phase, letter in enumerate(letters)}


def _set_final_questionnaire_context(conf):
    """The recall aid for the final page (each block's label, goal and last list, in block order) and, for a final
    page that ranks the approaches, the ranking questions (rows in the fixed order A, B, C)."""
    participation_id = session.get("participation_id")
    models = get_effective_models(conf)
    # study option recall_steering_line (author 2026-11-28, Q3; default off): one neutral line per block saying how it
    # was steered, from the block's own control (display only)
    steered = bool(conf.get("recall_steering_line"))
    monitoring = conf.get("selection_scope") == "every_list"
    study_goal = goals.scope_of(conf) == "study"
    asks_goal = goals.goal_required(conf)  # a study without a goal shows none in the recall aid
    blocks = []
    letters = _block_letters(conf)
    for phase in range(len(models)):
        block = {
            "name": phase_display_name(conf, phase, fallback=approach_label(phase)) or "",
            "label": letters[phase] if phase < len(letters) else "",
            "goal": None if (monitoring and study_goal) or not asks_goal else goals.goal_for_block(conf, phase),
            "steered": recall.steering_line(model_page_control(conf, models[phase])[0]) if steered else "",
        }
        if monitoring:
            # the movies the participant selected in this block, with the round (never the final list)
            block["selected"] = recall.selected_movies(participation_id, phase) if participation_id else []
        else:
            block["items"] = recall.last_list(participation_id, phase) if participation_id else []
        blocks.append(block)
    comparison = conf.get("final_comparison_format") or ranking.FORMATS[0]
    if monitoring:
        recall_html = recall.render_selected_recall_html(
            blocks, goals.get_study_goal() or "" if (study_goal and asks_goal) else "",
            int(conf.get("num_iterations", 3)))
    else:
        recall_html = recall.render_recall_html(blocks, show_goal=asks_goal)
    session["questionnaire_context"] = {
        "RECALL_HTML": recall_html,
        "RECALL_INTRO": ("Here are the movies you selected in each approach." if monitoring
                         else "Here is what you asked for and what you got in each approach."),
        "RANKING_HTML": ranking.render_comparison_html(_block_letters(conf), comparison, names=_block_names(conf)),
        "COMPARISON_HINT": ranking.HINTS[comparison],
    }


def goal_needed_before_steering(conf=None):
    """True while the participant still owes a goal (``require_goal``) before iteration 1: with goal_scope "study" (the
    default) the one study goal, asked once before the first block; with "block" the current block's goal."""
    conf = normalize_study_config(conf or load_user_study_config(session.get("user_study_id")))
    if not goals.goal_required(conf):
        return False
    if int(session.get("iteration", 1) or 1) > 1:
        return False
    return not goals.goal_for_block(conf, int(session.get("current_phase", 0) or 0))


@bp.route("/goal", methods=["GET", "POST"])
def goal():
    """The goal field: with goal_scope "study" (default) shown once, before the first block, and written as one
    ``study-goal`` event; with "block" shown before iteration 1 of every block (a ``goal-text`` event per block)."""
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    phase = int(session.get("current_phase", 0) or 0)
    scope = goals.scope_of(conf)
    if not goal_needed_before_steering(conf):
        return redirect(url_for(f"{PLUGIN_NAME}.steering"))
    error, text = None, ""
    if request.method == "POST":
        text, error = goals.clean_goal(request.form.get("goal"), scope)
        if error is None:
            participation_id = session.get("participation_id")
            if scope == "study":
                if participation_id:
                    audit.record_study_goal(text, participation_id=participation_id)
                goals.remember_study_goal(text)
            else:
                if participation_id:
                    audit.record_goal(text, participation_id=participation_id, approach_index=phase)
                goals.remember_goal(phase, text)
            return redirect(url_for(f"{PLUGIN_NAME}.steering"))
    models = get_effective_models(conf)
    name = phase_display_name(
        conf, phase, fallback=models[phase].get("name", approach_label(phase)) if phase < len(models) else None
    )
    if scope == "study":
        name = "Your goal"  # the one goal of the whole study is not named after an approach
    html = render_template(
        "goal_entry.html",
        title=name or "Your goal",
        approach_name=name or "Your goal",
        goal_text=text,
        error=error,
        max_chars=goals.GOAL_MAX_CHARS,
        part=phase + 1,  # "Part n of 3" (display only)
        parts=len(models),
        scope=scope,
    )
    return html, (400 if error else 200)


def _do_advance_phase(next_phase_idx):
    session["current_phase"] = next_phase_idx
    session["iteration"] = 1
    session["cumulative_adjustments"] = {}
    session["feature_adjustments"] = {}
    # A-3: concepts touched in the previous approach must not carry over.
    session["user_touched_features"] = []
    session["boosted_liked_ids"] = []
    session["iteration_preferences_approved"] = False
    session["iteration_locked_final"] = False
    session.pop("excluded_movies_from_text", None)
    # Belt-and-suspenders: the scope check in /parse-text-steering already
    # filters by (guid, phase), so a stale entry here would be invisible.
    # Drop it anyway so the session payload doesn't carry dead bytes
    # forward across N phases.
    session.pop("last_text_steering", None)
    session.pop("text_requests", None)  # condition T: the block's requests start empty
    session.pop("example_marks", None)  # condition C: marks never act in another block (scoped anyway)
    if session.get("participation_id"):
        conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
        audit.ensure_approach_run(
            session.get("participation_id"), approach_index=next_phase_idx, conf=conf
        )
    return redirect(url_for(f"{PLUGIN_NAME}.goal"))


def _starting_selection_fields(participation_id, phase):
    """approach-complete's additive fields: the movies confirmed on the block's starting list (absent when it was never
    confirmed: selection_scope legacy). final_liked_* keep their meaning (the block's last confirmation)."""
    ids = selections.starting_confirmation(participation_id, phase)
    if ids is None:
        return {}
    return {"starting_liked_count": len(ids), "starting_liked_movie_ids": ids}


@bp.route("/next-phase", methods=["GET"])
def next_phase():
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    if not conf:
        return redirect(url_for(f"{PLUGIN_NAME}.finish_user_study"))

    models = get_effective_models(conf)
    current_phase = session.get("current_phase", 0)
    next_phase_idx = current_phase + 1
    current_phase_model_name = phase_name_in_sentence(
        conf,
        current_phase,
        fallback=get_active_model_config(conf, current_phase).get(
            "name", approach_label(current_phase)
        ),
    )
    phase_questionnaire_title = f"Questionnaire for {current_phase_model_name}"
    # "Part n of 3" under the title (display only; the questionnaire's items are unchanged)
    phase_part_hint = f"Part {current_phase + 1} of {len(models)}" if len(models) > 1 else ""

    participation_id = session.get("participation_id")
    if participation_id:
        approach_name = (
            models[current_phase].get("name", f"Model {current_phase}")
            if current_phase < len(models)
            else "unknown"
        )
        approach_run = audit.ensure_approach_run(
            participation_id, approach_index=current_phase, conf=conf
        )
        current_liked = session.get("persistent_liked_by_phase", {}).get(
            str(int(current_phase)), []
        )
        audit.complete_approach_run(
            current_phase,
            participation_id=participation_id,
            summary={
                "approach_name": approach_name,
                "iterations_used": session.get("iteration", 1),
                **block_finish.summary_fields(session.get("iteration", 1)),  # finished_early, rounds_used
                "final_liked_count": len(current_liked or []),
                "final_liked_movie_ids": current_liked or [],
                "total_slider_changes": int(approach_run.total_slider_changes or 0),
                **_starting_selection_fields(participation_id, current_phase),
            },
        )

    if next_phase_idx >= len(models):
        phase_questionnaire_file = get_phase_questionnaire_filename(conf, current_phase)
        if phase_questionnaire_exists(conf, current_phase):
            session["pending_next_phase"] = None
            _set_approach_questionnaire_context(conf, current_phase)
            return redirect(
                url_for(
                    "utils.final_questionnaire",
                    questionnaire_file=phase_questionnaire_file,
                    continuation_url=url_for(f"{PLUGIN_NAME}._advance_phase"),
                    title_override=phase_questionnaire_title,
                    header_override=phase_questionnaire_title,
                    hint_override=phase_part_hint,
                    finish_override="Continue to the rest of the study",
                    hide_embedded_questionnaire_heading=1,
                )
            )
        return redirect(url_for(f"{PLUGIN_NAME}.finish_user_study"))

    phase_questionnaire_file = get_phase_questionnaire_filename(conf, current_phase)
    if phase_questionnaire_exists(conf, current_phase):
        session["pending_next_phase"] = next_phase_idx
        _set_approach_questionnaire_context(conf, current_phase)
        return redirect(
            url_for(
                "utils.final_questionnaire",
                questionnaire_file=phase_questionnaire_file,
                continuation_url=url_for(f"{PLUGIN_NAME}._advance_phase"),
                title_override=phase_questionnaire_title,
                header_override=phase_questionnaire_title,
                hint_override=phase_part_hint,
                finish_override="Continue to the rest of the study",
                hide_embedded_questionnaire_heading=1,
            )
        )

    return _do_advance_phase(next_phase_idx)


@bp.route("/_advance-phase", methods=["GET", "POST"])
def _advance_phase():
    # The answers are stored only while a block waits for its questionnaire. The form does not say which block it
    # belongs to, and the first post already moves current_phase on, so a second post (double click, back button)
    # would otherwise be stored as the answers of the NEXT block, and the analysis keeps the first answer per block.
    if request.method == "POST" and "pending_next_phase" in session:
        participation_id = session.get("participation_id")
        if participation_id and "final_questionnaire_data" in request.form:
            data = _extract_questionnaire_answers(request.form)
            current_phase = session.get("current_phase", 0)
            audit.record_questionnaire_response(
                "approach",
                data,
                participation_id=participation_id,
                approach_index=current_phase,
                questionnaire_file=get_phase_questionnaire_filename(
                    normalize_study_config(load_user_study_config(session.get("user_study_id"))),
                    current_phase,
                ),
            )

    next_phase_idx = session.pop("pending_next_phase", "missing")
    if next_phase_idx is None:
        return redirect(url_for(f"{PLUGIN_NAME}.finish_user_study"))
    if next_phase_idx == "missing":
        return redirect(url_for(f"{PLUGIN_NAME}.steering"))
    return _do_advance_phase(next_phase_idx)


def _forced_choice_derived(conf, answers):
    """A/B answers of the final page mapped back to the conditions (empty without forced choices)."""
    labels = get_approach_labels()
    if not labels or not any(f in answers for f in assignment.FORCED_CHOICE_FIELDS):
        return {}
    model_ids = [m.get("id") for m in normalize_study_config(conf).get("models", [])]
    return {
        "forced_choice_conditions": assignment.forced_choice_conditions(answers, model_ids, labels),
        "label_to_condition": assignment.label_to_condition(model_ids, labels),
    }


def _ranking_derived(conf, answers):
    """``(derived, problems)`` of a final page that ranks the approaches (service/ranking.py): the ranks mapped back
    to the conditions (rank_conditions), the pairwise choices read from them (rank_pairwise) and the participant's
    label mapping. ``problems`` is non-empty when a question is not a ranking (a tie or a missing place)."""
    labels = get_approach_labels()
    model_ids = [m.get("id") for m in normalize_study_config(conf).get("models", [])]
    if not labels or len(labels) != len(model_ids):
        return {}, ["no label mapping for this participant"]
    ranks, problems = ranking.read_ranks(answers, labels)
    if problems:
        return {}, problems
    l2c = assignment.label_to_condition(model_ids, labels)
    rank_conditions = ranking.ranks_to_conditions(ranks, l2c)
    return {
        "rank_conditions": rank_conditions,
        "rank_pairwise": ranking.pairwise_from_ranks(rank_conditions, model_ids),
        "label_to_condition": l2c,
    }, []


def _best_worst_derived(conf, answers):
    """``(derived, problems, answers)`` of a final page with the best/worst questions: the complete order (best, middle,
    worst) rebuilt from the two answers of every criterion, mapped to the conditions and written into the fields the
    ranking wrote (rank_conditions, rank_pairwise) and the per-label rank answers; the raw answers stay. ``problems`` is
    non-empty when a question is unanswered or the second answer equals the first (the page prevents it; a tampered post
    or a browser without JavaScript is refused here)."""
    labels = get_approach_labels()
    model_ids = [m.get("id") for m in normalize_study_config(conf).get("models", [])]
    if not labels or len(labels) != len(model_ids):
        return {}, ["no label mapping for this participant"], answers
    ranks, problems, raw = ranking.read_best_worst(answers, labels)
    if problems:
        return {}, problems, answers
    l2c = assignment.label_to_condition(model_ids, labels)
    rank_conditions = ranking.ranks_to_conditions(ranks, l2c)
    derived = {
        "rank_conditions": rank_conditions,
        "rank_pairwise": ranking.pairwise_from_ranks(rank_conditions, model_ids),
        "label_to_condition": l2c,
        "comparison_format": "best_worst",
        "best_worst_conditions": ranking.best_worst_conditions(raw, l2c),
    }
    return derived, [], {**answers, **ranking.derived_rank_answers(ranks)}


@bp.route("/_complete-study", methods=["GET", "POST"])
def _complete_study():
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    participation_id = session.get("participation_id")
    if (
        request.method == "POST"
        and "final_questionnaire_data" in request.form
        and participation_id is not None
    ):
        answers = _extract_questionnaire_answers(request.form)
        if ranking.is_best_worst_page(answers) or (
            ranking.comparison_required(conf) and not ranking.is_ranking_page(answers)
        ):
            derived, problems, answers = _best_worst_derived(conf, answers)
            if problems:
                audit.record_event(
                    "ui-event",
                    participation_id=participation_id,
                    allow_no_approach=True,
                    modality="questionnaire",
                    raw_payload={"action": "final-ranking-rejected", "source": "server", "problems": problems,
                                 "format": "best_worst"},
                )
                return redirect(url_for(f"{PLUGIN_NAME}.finish_user_study", rank_error=1))
        elif ranking.is_ranking_page(answers):
            derived, problems = _ranking_derived(conf, answers)
            if problems:
                # The page's own check normally prevents this; the answers are not stored and the page comes back.
                audit.record_event(
                    "ui-event",
                    participation_id=participation_id,
                    allow_no_approach=True,
                    modality="questionnaire",
                    raw_payload={"action": "final-ranking-rejected", "source": "server", "problems": problems},
                )
                return redirect(url_for(f"{PLUGIN_NAME}.finish_user_study", rank_error=1))
        else:
            derived = _forced_choice_derived(conf, answers)
        audit.record_questionnaire_response(
            "final",
            answers,
            participation_id=participation_id,
            questionnaire_file=conf.get("questionnaire_file"),
            derived=derived,
        )
    _finalize_study_completion()
    return redirect(url_for("utils.finish"))


@bp.route("/finish-user-study")
@multi_lang
def finish_user_study():
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    has_final_q = conf and questionnaire_exists(conf)
    print(
        f"[finish_user_study] conf has questionnaire_file: "
        f"{bool(conf and 'questionnaire_file' in conf)}, "
        f"file exists: {has_final_q}, guid: {session.get('user_study_guid', '(none)')}"
    )
    if has_final_q:
        # a ranking the server refused (the page's own check normally stops it): say so at the top of the page
        rank_error = ""
        if request.args.get("rank_error"):
            rank_error = (ranking.BEST_WORST_MESSAGE if conf.get("final_comparison_format") == "best_worst"
                          else ranking.TIE_MESSAGE)
        _set_final_questionnaire_context(conf)
        return redirect(
            url_for(
                "utils.final_questionnaire",
                questionnaire_file=conf.get("questionnaire_file"),
                continuation_url=url_for(f"{PLUGIN_NAME}._complete_study"),
                header_override="Final Comparison Questionnaire",
                hint_override=rank_error,
                hide_embedded_questionnaire_heading=1,
            )
        )
    _finalize_study_completion()
    return redirect(url_for("utils.finish"))
